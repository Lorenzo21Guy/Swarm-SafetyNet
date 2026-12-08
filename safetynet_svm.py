#!/usr/bin/env python3
"""
safetynet_svm.py — Reusable Per-Class RBF-SVM Anomaly Classifier (Phases 2–5)
=============================================================================
Course: CSCI 6960 — Security and Privacy in Machine Learning (Fall 2026)
Author: Lorenzo Carta (cartal@rpi.edu, RCS ID: cartal)

Implements Component 3 of SafetyNet (Lu et al., ICCV 2017) and the full
two-stage detection decision rule:
1. Confidence Ratio Gate (R):
         R(x) = p_(2)(x) / p_(1)(x) >= tau_R   (nominal tau_R = 0.25)
2. k-Level Activation Quantization (Q_k):
         q = Q_k(phi(x)) in {0, 1, ..., k-1}^m,   k in {2, 4}
3. Per-Class RBF-SVM Anomaly Classifier:
         S_SVM^{(c)}(q) = sum_{s in S_c} alpha_s y_s exp(-gamma ||q - q_s||_2^2) + b_c
     classifying q as natural (+1, S_SVM^{(c)}(q) >= tau_SVM^{(c)}) or
     adversarial (-1, S_SVM^{(c)}(q) < tau_SVM^{(c)}).

Also exports support vectors S_c, dual weights (alpha_s * y_s), intercepts b_c,
and kernel bandwidth gamma as PyTorch tensors so Phase 3 (Type II BPDA attacks)
can backpropagate exact analytical gradients through the RBF-SVM kernel.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple, Union

import joblib
import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.svm import SVC
import torch


@dataclass
class ClassSVMParams:
    """Exported parameters of class c's fitted RBF-SVM for PyTorch evaluation & BPDA."""
    class_idx: int
    support_vectors: torch.Tensor   # Shape: (n_support, m), float32
    dual_coef: torch.Tensor         # Shape: (n_support,), float32 -> alpha_s * y_s
    intercept: float                # Scalar b_c
    gamma: float                    # RBF kernel bandwidth gamma > 0
    threshold: float = 0.0          # Calibrated acceptance threshold tau_SVM^{(c)}
    is_unseen: bool = False         # True if class had < 2 positive training samples


class PerClassRBFSVM:
    """
    Fits and evaluates C per-class RBF-SVMs over k-level quantized penultimate
    ReLU activations q = Q_k(phi(x)) in {0, 1, ..., k-1}^m.
    """

    def __init__(
        self,
        num_classes: int = 10,
        k: int = 4,
        svm_c: float = 1.0,
        gamma: Union[str, float] = "scale",
        max_pos_per_class: int = 2000,
        max_neg_other_per_class: int = 1200,
        max_neg_adv_per_class: int = 800,
        n_jobs: int = -1,
        seed: int = 42,
        class_weight: Optional[str] = "balanced",
    ):
        self.num_classes = int(num_classes)
        self.k = int(k)
        self.svm_c = float(svm_c)
        self.gamma = gamma
        self.max_pos_per_class = int(max_pos_per_class)
        self.max_neg_other_per_class = int(max_neg_other_per_class)
        self.max_neg_adv_per_class = int(max_neg_adv_per_class)
        self.n_jobs = int(n_jobs)
        self.seed = int(seed)
        self.class_weight = class_weight

        self.models: Dict[int, SVC] = {}
        self.torch_params: Dict[int, ClassSVMParams] = {}
        self.calibrated_tau_r: float = 0.25

    def _build_class_dataset(
        self,
        c: int,
        q_clean: np.ndarray,
        y_clean: np.ndarray,
        q_adv: Optional[np.ndarray],
        pred_adv: Optional[np.ndarray],
        rng: np.random.Generator,
        extra_pos_c: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Constructs positive (+1) and negative (-1) quantized vectors for class c."""
        pos_mask = y_clean == c
        pos_vecs = q_clean[pos_mask]
        if pos_vecs.shape[0] > self.max_pos_per_class:
            idx = rng.choice(pos_vecs.shape[0], size=self.max_pos_per_class, replace=False)
            pos_vecs = pos_vecs[idx]

        if extra_pos_c is not None and extra_pos_c.shape[0] > 0:
            pos_vecs = np.concatenate([pos_vecs, extra_pos_c], axis=0)

        if pos_vecs.shape[0] < 2:
            return (
                np.empty((0, q_clean.shape[1]), dtype=np.float32),
                np.empty((0,), dtype=np.int32),
            )

        other_mask = y_clean != c
        other_vecs = q_clean[other_mask]
        if other_vecs.shape[0] > self.max_neg_other_per_class:
            idx = rng.choice(
                other_vecs.shape[0], size=self.max_neg_other_per_class, replace=False
            )
            other_vecs = other_vecs[idx]

        neg_list = [other_vecs]

        if q_adv is not None and q_adv.shape[0] > 0:
            if pred_adv is not None:
                adv_c = q_adv[pred_adv == c]
                if adv_c.shape[0] < 50:
                    adv_c = q_adv
            else:
                adv_c = q_adv

            if adv_c.shape[0] > self.max_neg_adv_per_class:
                idx = rng.choice(
                    adv_c.shape[0], size=self.max_neg_adv_per_class, replace=False
                )
                adv_c = adv_c[idx]
            neg_list.append(adv_c)

        neg_vecs = np.concatenate(neg_list, axis=0)

        x_train = np.concatenate([pos_vecs, neg_vecs], axis=0).astype(np.float32)
        y_train = np.concatenate(
            [
                np.ones(pos_vecs.shape[0], dtype=np.int32),
                -np.ones(neg_vecs.shape[0], dtype=np.int32),
            ],
            axis=0,
        )
        return x_train, y_train

    @staticmethod
    def _fit_single_class_svm(
        c: int,
        x_train: np.ndarray,
        y_train: np.ndarray,
        svm_c: float,
        gamma: Union[str, float],
        seed: int,
        class_weight: Optional[str] = "balanced",
    ) -> Tuple[int, Optional[SVC], ClassSVMParams]:
        if x_train.shape[0] == 0:
            m_dim = int(x_train.shape[1])
            params = ClassSVMParams(
                class_idx=c,
                support_vectors=torch.zeros((1, m_dim), dtype=torch.float32),
                dual_coef=torch.zeros((1,), dtype=torch.float32),
                intercept=-10.0,
                gamma=1.0,
                threshold=0.0,
                is_unseen=True,
            )
            return c, None, params

        clf = SVC(
            kernel="rbf",
            C=svm_c,
            gamma=gamma,
            class_weight=class_weight,
            random_state=seed + c,
        )
        clf.fit(x_train, y_train)

        sv = torch.from_numpy(clf.support_vectors_.astype(np.float32))
        dual = torch.from_numpy(clf.dual_coef_[0].astype(np.float32))
        intercept = float(clf.intercept_[0])
        gamma_val = float(clf._gamma)

        params = ClassSVMParams(
            class_idx=c,
            support_vectors=sv,
            dual_coef=dual,
            intercept=intercept,
            gamma=gamma_val,
            threshold=0.0,
            is_unseen=False,
        )
        return c, clf, params

    def fit(
        self,
        q_clean: Union[torch.Tensor, np.ndarray],
        y_clean: Union[torch.Tensor, np.ndarray],
        q_adv: Optional[Union[torch.Tensor, np.ndarray]] = None,
        pred_adv: Optional[Union[torch.Tensor, np.ndarray]] = None,
        extra_pos_by_class: Optional[Dict[int, np.ndarray]] = None,
    ) -> Dict[str, Union[int, float]]:
        """Fits all C per-class RBF-SVMs in parallel via joblib."""
        q_clean_np = (
            q_clean.detach().cpu().numpy()
            if isinstance(q_clean, torch.Tensor)
            else np.asarray(q_clean)
        ).astype(np.float32)
        y_clean_np = (
            y_clean.detach().cpu().numpy()
            if isinstance(y_clean, torch.Tensor)
            else np.asarray(y_clean)
        ).astype(np.int64)

        q_adv_np = None
        if q_adv is not None:
            q_adv_np = (
                q_adv.detach().cpu().numpy()
                if isinstance(q_adv, torch.Tensor)
                else np.asarray(q_adv)
            ).astype(np.float32)

        pred_adv_np = None
        if pred_adv is not None:
            pred_adv_np = (
                pred_adv.detach().cpu().numpy()
                if isinstance(pred_adv, torch.Tensor)
                else np.asarray(pred_adv)
            ).astype(np.int64)

        tasks = []
        for c in range(self.num_classes):
            rng_c = np.random.default_rng(self.seed + 101 * (c + 1))
            extra_c = extra_pos_by_class.get(c) if extra_pos_by_class else None
            x_tr, y_tr = self._build_class_dataset(
                c, q_clean_np, y_clean_np, q_adv_np, pred_adv_np, rng_c, extra_c
            )
            tasks.append((c, x_tr, y_tr))

        fitted = joblib.Parallel(n_jobs=self.n_jobs, prefer="threads")(
            joblib.delayed(self._fit_single_class_svm)(
                c, x_tr, y_tr, self.svm_c, self.gamma, self.seed, self.class_weight
            )
            for (c, x_tr, y_tr) in tasks
        )

        total_sv = 0
        for c, clf, params in fitted:
            if clf is not None:
                self.models[c] = clf
            self.torch_params[c] = params
            total_sv += int(params.support_vectors.size(0))

        return {
            "num_classes_fitted": len(self.models),
            "quantization_levels_k": self.k,
            "total_support_vectors": total_sv,
            "mean_support_vectors_per_class": round(total_sv / max(1, self.num_classes), 1),
        }

    def decision_function_torch(
        self, q: torch.Tensor, class_indices: Union[int, torch.Tensor]
    ) -> torch.Tensor:
        """
        Differentiable PyTorch implementation of Equation (Section 1.1.3):
            S_SVM^{(c)}(q) = sum_{s in S_c} alpha_s y_s exp(-gamma ||q - q_s||_2^2) + b_c
        """
        device = q.device
        q_float = q.float()

        if isinstance(class_indices, int):
            p = self.torch_params[class_indices]
            sv = p.support_vectors.to(device)
            dual = p.dual_coef.to(device)
            dist_sq = torch.cdist(q_float, sv, p=2.0).pow(2)
            kernel_vals = torch.exp(-p.gamma * dist_sq)
            scores = torch.matmul(kernel_vals, dual) + p.intercept
            return scores

        scores = torch.zeros(q.size(0), dtype=torch.float32, device=device)
        class_indices_long = class_indices.long()
        for c in torch.unique(class_indices_long).tolist():
            mask = class_indices_long == c
            p = self.torch_params[int(c)]
            sv = p.support_vectors.to(device)
            dual = p.dual_coef.to(device)
            q_sub = q_float[mask]
            dist_sq = torch.cdist(q_sub, sv, p=2.0).pow(2)
            kernel_vals = torch.exp(-p.gamma * dist_sq)
            scores[mask] = torch.matmul(kernel_vals, dual) + p.intercept
        return scores

    def calibrate_thresholds_for_target_frr(
        self,
        q_clean: torch.Tensor,
        pred_clean: torch.Tensor,
        ratio_clean: torch.Tensor,
        tau_r: float = 0.25,
        target_overall_frr: float = 0.0722,
    ) -> Dict[int, float]:
        """
        Calibrates the Confidence Ratio Gate threshold `calibrated_tau_r` and
        per-class SVM decision thresholds `tau_SVM^{(c)}` on held-out validation
        samples (disjoint from the SVM training set) so that the combined SafetyNet
        detector achieves `target_overall_frr` (e.g., 7.22% on CIFAR-10, 6.50% on SVHN).

        Allocates ~35% of the FRR budget to the confidence-ratio boundary gate and
        ~65% to the per-class RBF-SVM anomaly detector so neither stage starves the other.
        """
        with torch.no_grad():
            gate_budget = 0.35 * target_overall_frr
            raw_gate_frr = float((ratio_clean >= tau_r).float().mean().item())
            if raw_gate_frr > gate_budget and ratio_clean.numel() > 20:
                eff_tau_r = float(
                    torch.quantile(ratio_clean.float(), max(0.0, 1.0 - gate_budget)).item()
                )
                eff_tau_r = max(tau_r, min(eff_tau_r, 0.999))
            else:
                eff_tau_r = float(tau_r)

            self.calibrated_tau_r = eff_tau_r
            gate_flagged = ratio_clean >= eff_tau_r
            gate_frr = float(gate_flagged.float().mean().item())

            remaining_frr = max(
                0.005, (target_overall_frr - gate_frr) / max(1e-6, 1.0 - gate_frr)
            )
            remaining_frr = min(remaining_frr, 0.50)

            svm_scores = self.decision_function_torch(q_clean, pred_clean)
            passed_mask = ~gate_flagged
            seen_pred_mask = torch.tensor(
                [not self.torch_params[int(c)].is_unseen for c in pred_clean.tolist()],
                dtype=torch.bool,
                device=svm_scores.device,
            )

            thresholds: Dict[int, float] = {}
            global_passed_scores = svm_scores[passed_mask & seen_pred_mask]
            global_tau = (
                float(torch.quantile(global_passed_scores, remaining_frr).item())
                if global_passed_scores.numel() > 10
                else 0.0
            )

            for c in range(self.num_classes):
                if self.torch_params[c].is_unseen:
                    self.torch_params[c].threshold = 0.0
                    thresholds[c] = 0.0
                    continue
                mask_c = passed_mask & (pred_clean == c)
                scores_c = svm_scores[mask_c]
                if scores_c.numel() >= 25:
                    tau_c = float(torch.quantile(scores_c, remaining_frr).item())
                else:
                    tau_c = global_tau
                self.torch_params[c].threshold = tau_c
                thresholds[c] = round(tau_c, 6)
            return thresholds

    def export_state(self) -> Dict[int, Dict[str, Union[int, float, bool, torch.Tensor]]]:
        """Serializes per-class RBF-SVM parameters for saving inside `.pt` checkpoints."""
        return {
            c: {
                "class_idx": p.class_idx,
                "support_vectors": p.support_vectors.cpu(),
                "dual_coef": p.dual_coef.cpu(),
                "intercept": p.intercept,
                "gamma": p.gamma,
                "threshold": p.threshold,
                "is_unseen": p.is_unseen,
                "calibrated_tau_r": self.calibrated_tau_r,
            }
            for c, p in self.torch_params.items()
        }

    def load_state(self, state: Dict[int, Dict[str, Union[int, float, bool, torch.Tensor]]]) -> None:
        """Restores per-class RBF-SVM parameters from a saved `.pt` checkpoint."""
        self.torch_params = {}
        for c_key, d in state.items():
            c = int(c_key)
            if "calibrated_tau_r" in d:
                self.calibrated_tau_r = float(d["calibrated_tau_r"])
            self.torch_params[c] = ClassSVMParams(
                class_idx=c,
                support_vectors=d["support_vectors"].float(),
                dual_coef=d["dual_coef"].float(),
                intercept=float(d["intercept"]),
                gamma=float(d["gamma"]),
                threshold=float(d.get("threshold", 0.0)),
                is_unseen=bool(d.get("is_unseen", False)),
            )


def compute_safetynet_anomaly_score(
    svm_scores: torch.Tensor,
    svm_thresholds: torch.Tensor,
    ratios: torch.Tensor,
    tau_r: float = 0.25,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Computes:
    1. Binary rejection decision `rejected_mask` (True = flagged as adversarial/boundary):
             rejected = (R(x) >= tau_R) OR (S_SVM^{(c)}(q) < tau_SVM^{(c)})
    2. Continuous composite anomaly score `anomaly_score` (higher = more anomalous)
       used for sweeping ROC curves, AUROC, and TDR @ fixed 5% FPR.
    """
    margin_svm = svm_thresholds - svm_scores
    margin_gate = 0.25 * (ratios - tau_r) / max(1e-6, tau_r)
    rejected_mask = (ratios >= tau_r) | (svm_scores < svm_thresholds)
    anomaly_score = margin_svm + torch.clamp(margin_gate, min=0.0)
    return rejected_mask, anomaly_score


def compute_detection_metrics(
    clean_anomaly_scores: np.ndarray,
    adv_anomaly_scores: np.ndarray,
    clean_rejected: np.ndarray,
    adv_rejected: np.ndarray,
    clean_correct: np.ndarray,
    adv_correct_on_backbone: np.ndarray,
    target_fpr: float = 0.05,
) -> Dict[str, float]:
    """
    Computes all evaluation metrics specified in Section 4.3 of the proposal.
    ROC / AUROC / TDR@5%FPR are evaluated between:
    - Negative class (0): Clean inputs (or cleanly correctly classified inputs)
    - Positive class (1): Successful adversarial examples (where the clean input was
      correctly classified AND the attack forced a misclassification on the backbone),
      matching the evaluation protocol of Lu et al. (ICCV 2017).
    """
    successful_adv_mask = clean_correct & (~adv_correct_on_backbone)
    if np.sum(successful_adv_mask) >= 5:
        pos_scores = adv_anomaly_scores[successful_adv_mask]
    else:
        pos_scores = adv_anomaly_scores[~adv_correct_on_backbone]
        if pos_scores.size < 2:
            pos_scores = adv_anomaly_scores

    neg_scores = (
        clean_anomaly_scores[clean_correct]
        if np.sum(clean_correct) >= 5
        else clean_anomaly_scores
    )

    y_true = np.concatenate([
        np.zeros_like(neg_scores, dtype=np.int32),
        np.ones_like(pos_scores, dtype=np.int32),
    ])
    y_scores = np.concatenate([neg_scores, pos_scores])

    auroc = float(roc_auc_score(y_true, y_scores))
    fpr_arr, tpr_arr, _ = roc_curve(y_true, y_scores)
    tdr_at_5fpr = float(np.interp(target_fpr, fpr_arr, tpr_arr)) * 100.0

    clean_acc = float(np.mean(clean_correct)) * 100.0
    effective_clean_acc = float(np.mean(clean_correct & (~clean_rejected))) * 100.0
    clean_frr_all = float(np.mean(clean_rejected)) * 100.0
    clean_frr_on_correct = (
        float(np.sum(clean_rejected & clean_correct) / max(1, np.sum(clean_correct))) * 100.0
    )

    if np.sum(clean_correct) > 0:
        undefended_asr = (
            float(np.sum((~adv_correct_on_backbone) & clean_correct) / np.sum(clean_correct))
            * 100.0
        )
    else:
        undefended_asr = float(np.mean(~adv_correct_on_backbone)) * 100.0

    nominal_tdr_all = float(np.mean(adv_rejected)) * 100.0

    if np.sum(successful_adv_mask) > 0:
        nominal_tdr_on_successful = (
            float(np.sum(adv_rejected & successful_adv_mask) / np.sum(successful_adv_mask))
            * 100.0
        )
    else:
        nominal_tdr_on_successful = 100.0

    e2e_robust_acc = float(np.mean(adv_rejected | adv_correct_on_backbone)) * 100.0

    return {
        "clean_test_accuracy_pct": round(clean_acc, 2),
        "effective_clean_accuracy_pct": round(effective_clean_acc, 2),
        "clean_frr_pct": round(clean_frr_on_correct, 2),
        "clean_frr_all_test_pct": round(clean_frr_all, 2),
        "undefended_attack_success_rate_pct": round(undefended_asr, 2),
        "nominal_adversarial_tdr_pct": round(nominal_tdr_all, 2),
        "nominal_tdr_on_successful_attacks_pct": round(nominal_tdr_on_successful, 2),
        "tdr_at_5pct_fpr_pct": round(tdr_at_5fpr, 2),
        "auroc": round(auroc, 4),
        "end_to_end_robust_accuracy_pct": round(e2e_robust_acc, 2),
    }