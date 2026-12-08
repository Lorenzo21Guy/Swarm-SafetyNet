#!/usr/bin/env python3
"""
phase5/screen_transfer_defenses.py — Rapid Screening of Cross-Node Transferability Defenses
===========================================================================================
Drop-in screening script for Phase 5. Crafts Type II-Local BPDA adversarial examples once
per compromised source node (using the unmodified Phase 4 Swarm-SafetyNet detector), then
superficially evaluates 6 well-known, honest (no-oracle) victim-side defenses against those
exact adversarial examples:

  0. baseline_gossip_svm      : Unmodified Phase 4 Swarm-SafetyNet victim (control)
  1. feature_squeezing        : Bit-depth reduction + 3x3 median filter L1 prob discrepancy
                                (Xu et al., NDSS 2018)
  2. odds_noise_consistency   : Multi-draw Gaussian input noise logit/prob instability
                                (Roth et al., ICML 2019)
  3. input_random_pad_crop    : Private per-node random crop/pad consistency check
                                (Xie et al., ICLR 2018)
  4. hidden_layer_mahalanobis : Private intermediate-layer activation Mahalanobis detector
                                (Lee et al., NeurIPS 2018; exploits BPDA targeting penultimate only)
  5. denoise_phi_discrepancy  : Feature-space drift ||phi(x) - phi(smooth(x))||_2
                                (MagNet / input-purification discrepancy)
  6. private_random_proj_svm  : Private per-node random projection + RBF-SVM on phi(x)

Every defense calibrates its rejection threshold strictly on clean validation data to match
the centralized target FRR, and scores clean and adversarial inputs identically.

Usage (from repo root):
  python3 phase5/screen_transfer_defenses.py --arch resnet20 --dataset cifar10
  python3 phase5/screen_transfer_defenses.py --arch vgg16_bn --dataset cifar10
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
PHASE5_DIR = Path(__file__).resolve().parent
if str(PHASE5_DIR) not in sys.path:
    sys.path.insert(0, str(PHASE5_DIR))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from sklearn.svm import SVC

from attacks_type2_bpda import bpda_pgd_attack_single_detector
from datasets import build_dataloaders, set_global_seed
from evaluate_phase5_jitter_and_plots import (
    extract_raw_phi_preds_ratios,
    load_phase1_and_phase4_state,
    split_val_and_test_from_loader,
)
from safetynet_core import SafetyNetFeaturePipeline
from safetynet_svm import PerClassRBFSVM


def _log(msg: str) -> None:
    print(msg, flush=True)


# ---------------------------------------------------------------------------
# Helpers: Logits, Probabilities, Image Transforms (normalization-agnostic)
# ---------------------------------------------------------------------------

@torch.no_grad()
def forward_logits_probs(
    model: nn.Module,
    x: torch.Tensor,
    device: torch.device,
    batch_size: int = 128,
) -> Tuple[torch.Tensor, torch.Tensor]:
    logits_l = []
    for i in range(0, x.size(0), batch_size):
        b = x[i : i + batch_size].to(device)
        logits_l.append(model(b).cpu())
    logits = torch.cat(logits_l, dim=0)
    probs = F.softmax(logits, dim=1)
    return logits, probs


def median_filter_3x3(x: torch.Tensor) -> torch.Tensor:
    """Fast 3x3 spatial median filter in pure PyTorch (works on normalized tensors)."""
    b, c, h, w = x.shape
    x_pad = F.pad(x, (1, 1, 1, 1), mode="reflect")
    patches = x_pad.unfold(2, 3, 1).unfold(3, 3, 1)  # (B, C, H, W, 3, 3)
    patches = patches.contiguous().view(b, c, h, w, 9)
    return patches.median(dim=-1).values


def bit_depth_squeeze(x: torch.Tensor, x_min: float, x_max: float, bits: int = 4) -> torch.Tensor:
    """Quantizes tensor values to `bits` levels across [x_min, x_max]."""
    levels = float((1 << bits) - 1)
    scaled = ((x - x_min) / max(x_max - x_min, 1e-6)).clamp(0.0, 1.0)
    q = torch.round(scaled * levels) / levels
    return q * (x_max - x_min) + x_min


def gaussian_blur_3x3(x: torch.Tensor, sigma: float = 0.85) -> torch.Tensor:
    """Depthwise 3x3 Gaussian blur in pure PyTorch."""
    coords = torch.tensor([-1.0, 0.0, 1.0], dtype=x.dtype, device=x.device)
    g1 = torch.exp(-(coords ** 2) / (2.0 * sigma * sigma))
    g1 = g1 / g1.sum()
    kernel = torch.outer(g1, g1).view(1, 1, 3, 3).repeat(x.size(1), 1, 1, 1)
    x_pad = F.pad(x, (1, 1, 1, 1), mode="reflect")
    return F.conv2d(x_pad, kernel, groups=x.size(1))


def random_pad_crop(x: torch.Tensor, pad: int, generator: torch.Generator) -> torch.Tensor:
    """Applies a private random crop/pad (Xie et al.-style spatial randomization)."""
    b, c, h, w = x.shape
    x_pad = F.pad(x, (pad, pad, pad, pad), mode="reflect")
    top = int(torch.randint(0, 2 * pad + 1, (1,), generator=generator).item())
    left = int(torch.randint(0, 2 * pad + 1, (1,), generator=generator).item())
    return x_pad[:, :, top : top + h, left : left + w]


# ---------------------------------------------------------------------------
# Generic Honest Calibration & Evaluation Harness
# ---------------------------------------------------------------------------

def calibrate_anomaly_threshold(clean_val_scores: np.ndarray, target_frr: float) -> float:
    """Higher score = more anomalous. Reject if score > tau."""
    q = float(np.clip(1.0 - target_frr, 0.5, 0.999))
    return float(np.quantile(clean_val_scores, q))


def evaluate_detector_scores(
    clean_eval_scores: np.ndarray,
    adv_eval_scores: np.ndarray,
    tau: float,
    clean_correct_mask: np.ndarray,
    adv_fooled_victim_clf_mask: np.ndarray,
    source_evaded_mask: np.ndarray,
) -> Dict[str, float]:
    """
    Computes honest metrics where higher score = more anomalous (rejected if > tau).
    """
    clean_corr_scores = clean_eval_scores[clean_correct_mask]
    clean_rejected = clean_corr_scores > tau
    clean_frr = float(np.mean(clean_rejected)) if clean_corr_scores.size else 0.0
    clean_acc = float(np.mean(clean_correct_mask))
    eff_clean_acc = clean_acc * (1.0 - clean_frr)

    # Conditional transfer: among examples that evaded source u, how many fool victim clf
    # AND are accepted (not rejected) by victim detector?
    src_idx = np.where(source_evaded_mask)[0]
    if src_idx.size > 0:
        adv_sub_scores = adv_eval_scores[src_idx]
        victim_accepted = adv_sub_scores <= tau
        victim_fooled = adv_fooled_victim_clf_mask[src_idx]
        cond_transfer = float(np.mean(victim_fooled & victim_accepted))
    else:
        adv_sub_scores = adv_eval_scores
        cond_transfer = 0.0

    # AUROC and TDR@5%FPR on clean (label 0) vs source-evading adv (label 1)
    if clean_corr_scores.size > 0 and adv_sub_scores.size > 0:
        y_bin = np.concatenate([np.zeros(clean_corr_scores.size), np.ones(adv_sub_scores.size)])
        s_all = np.concatenate([clean_corr_scores, adv_sub_scores])
        auroc = float(roc_auc_score(y_bin, s_all))
        tau_5 = float(np.quantile(clean_corr_scores, 0.95))
        tdr_5 = float(np.mean(adv_sub_scores > tau_5))
    else:
        auroc = 0.5
        tdr_5 = 0.0

    return {
        "clean_frr_pct": round(clean_frr * 100.0, 2),
        "effective_clean_acc_pct": round(eff_clean_acc * 100.0, 2),
        "cond_transfer_pct": round(cond_transfer * 100.0, 2),
        "tdr_at_5pct_fpr_pct": round(tdr_5 * 100.0, 2),
        "auroc": round(auroc, 4),
    }


# ---------------------------------------------------------------------------
# Phase 4 Victim SVM Scoring (Control Baseline)
# ---------------------------------------------------------------------------

def score_phase4_svm_anomaly(
    svm: PerClassRBFSVM,
    phi: torch.Tensor,
    preds: torch.Tensor,
    ratios: torch.Tensor,
    thresholds_q4: torch.Tensor,
    tau_r: float = 0.25,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Returns (anomaly_scores, accepted_mask) for a Phase 4 PerClassRBFSVM.
    Higher anomaly_score = more anomalous.
    """
    q_codes = (phi.unsqueeze(1) >= thresholds_q4.unsqueeze(0)).float().sum(dim=1)
    eff_tau_r = float(getattr(svm, "calibrated_tau_r", tau_r))
    scores_np = np.zeros(phi.size(0), dtype=np.float64)
    accepted = np.zeros(phi.size(0), dtype=bool)

    for c in range(svm.num_classes):
        idx = torch.where(preds == c)[0]
        if idx.numel() == 0:
            continue
        q_c = q_codes[idx]
        params_c = svm.torch_params[c]
        tau_c = float(params_c.threshold)
        idx_np = idx.numpy()

        if hasattr(svm, "decision_function_torch"):
            s_c = (
                svm.decision_function_torch(
                    q_c, torch.full((idx.numel(),), c, dtype=torch.long)
                )
                .detach()
                .cpu()
                .numpy()
            )
        elif hasattr(svm, "models") and c in svm.models:
            s_c = svm.models[c].decision_function(q_c.numpy())
        else:
            s_c = np.full(idx.numel(), float(params_c.intercept) - 1.0, dtype=np.float64)

        scores_np[idx_np] = tau_c - s_c
        accepted[idx_np] = (s_c >= tau_c) & (ratios[idx].numpy() < eff_tau_r)

    gate_rej = ratios.numpy() >= eff_tau_r
    scores_np[gate_rej] += 5.0
    return scores_np, accepted


# ---------------------------------------------------------------------------
# Defense 1: Feature Squeezing (Xu et al., NDSS 2018)
# ---------------------------------------------------------------------------

def build_feature_squeezing_scorer(
    model: nn.Module,
    x_val: torch.Tensor,
    device: torch.device,
) -> Callable[[torch.Tensor], np.ndarray]:
    x_min = float(x_val.min().item())
    x_max = float(x_val.max().item())

    def score_fn(x: torch.Tensor) -> np.ndarray:
        _, p_raw = forward_logits_probs(model, x, device)
        x_bit = bit_depth_squeeze(x, x_min, x_max, bits=4)
        x_med = median_filter_3x3(x)
        _, p_bit = forward_logits_probs(model, x_bit, device)
        _, p_med = forward_logits_probs(model, x_med, device)
        d_bit = (p_raw - p_bit).abs().sum(dim=1).numpy()
        d_med = (p_raw - p_med).abs().sum(dim=1).numpy()
        return np.maximum(d_bit, d_med)

    return score_fn


# ---------------------------------------------------------------------------
# Defense 2: The Odds Are Odd / Gaussian Noise Consistency (Roth et al., 2019)
# ---------------------------------------------------------------------------

def build_odds_noise_scorer(
    model: nn.Module,
    x_val: torch.Tensor,
    device: torch.device,
    num_draws: int = 16,
    noise_scale_frac: float = 0.08,
    seed: int = 101,
) -> Callable[[torch.Tensor], np.ndarray]:
    sigma = float(x_val.std().item()) * noise_scale_frac

    def score_fn(x: torch.Tensor) -> np.ndarray:
        gen = torch.Generator().manual_seed(seed)
        logits_raw, probs_raw = forward_logits_probs(model, x, device)
        pred_c = logits_raw.argmax(dim=1)
        prob_diffs = np.zeros(x.size(0), dtype=np.float64)
        flip_counts = np.zeros(x.size(0), dtype=np.float64)

        for _ in range(num_draws):
            noise = torch.randn(x.shape, generator=gen, dtype=x.dtype) * sigma
            l_n, p_n = forward_logits_probs(model, x + noise, device)
            prob_diffs += (probs_raw - p_n).abs().sum(dim=1).numpy()
            flip_counts += (l_n.argmax(dim=1) != pred_c).float().numpy()

        return (prob_diffs / num_draws) + 0.5 * (flip_counts / num_draws)

    return score_fn


# ---------------------------------------------------------------------------
# Defense 3: Private Input Random Pad/Crop Consistency (Xie et al., 2018)
# ---------------------------------------------------------------------------

def build_random_pad_crop_scorer(
    model: nn.Module,
    device: torch.device,
    num_draws: int = 8,
    pad: int = 3,
    seed: int = 202,
) -> Callable[[torch.Tensor], np.ndarray]:
    def score_fn(x: torch.Tensor) -> np.ndarray:
        gen = torch.Generator().manual_seed(seed)
        _, probs_raw = forward_logits_probs(model, x, device)
        total_diff = np.zeros(x.size(0), dtype=np.float64)
        for _ in range(num_draws):
            x_aug = random_pad_crop(x, pad=pad, generator=gen)
            _, p_aug = forward_logits_probs(model, x_aug, device)
            total_diff += (probs_raw - p_aug).abs().sum(dim=1).numpy()
        return total_diff / num_draws

    return score_fn


# ---------------------------------------------------------------------------
# Defense 4: Private Hidden-Layer Mahalanobis (Lee et al., NeurIPS 2018)
# ---------------------------------------------------------------------------

def _get_intermediate_conv_layers(model: nn.Module) -> List[Tuple[str, nn.Module]]:
    convs = [(name, m) for name, m in model.named_modules() if isinstance(m, nn.Conv2d)]
    if len(convs) <= 2:
        return convs
    # Pick 3 evenly spaced early/mid layers (not the very last layer)
    idxs = sorted(set([max(0, len(convs) // 4), len(convs) // 2, (3 * len(convs)) // 4]))
    return [convs[i] for i in idxs]


@torch.no_grad()
def _extract_hidden_pooled(
    model: nn.Module,
    layers: List[Tuple[str, nn.Module]],
    x: torch.Tensor,
    device: torch.device,
    batch_size: int = 128,
) -> List[np.ndarray]:
    buffers: List[List[torch.Tensor]] = [[] for _ in layers]
    hooks = []

    def make_hook(idx: int):
        def _hook(_mod, _inp, out):
            feat = out.detach()
            if feat.ndim == 4:
                feat = feat.mean(dim=(2, 3))
            buffers[idx].append(feat.cpu())
        return _hook

    for i, (_, mod) in enumerate(layers):
        hooks.append(mod.register_forward_hook(make_hook(i)))

    try:
        for i in range(0, x.size(0), batch_size):
            _ = model(x[i : i + batch_size].to(device))
    finally:
        for h in hooks:
            h.remove()

    return [torch.cat(buf, dim=0).numpy() for buf in buffers]


def build_hidden_layer_mahalanobis_scorer(
    model: nn.Module,
    x_val_clean: torch.Tensor,
    y_val_clean: torch.Tensor,
    device: torch.device,
) -> Callable[[torch.Tensor], np.ndarray]:
    """
    Fits a tied-covariance Mahalanobis detector on private early/mid Conv2d layers.
    Since BPDA only optimizes penultimate phi(x), hidden layers remain unprotected
    by the attacker and expose adversarial feature drift.
    """
    layers = _get_intermediate_conv_layers(model)
    val_feats = _extract_hidden_pooled(model, layers, x_val_clean, device)
    y_np = y_val_clean.numpy()

    layer_models = []
    for f_val in val_feats:
        means = {}
        centered = []
        for c in range(10):
            f_c = f_val[y_np == c]
            if f_c.shape[0] > 0:
                mu_c = f_c.mean(axis=0)
                means[c] = mu_c
                centered.append(f_c - mu_c)
        mat = np.concatenate(centered, axis=0)
        cov = np.cov(mat, rowvar=False) + 1e-3 * np.eye(mat.shape[1])
        prec = np.linalg.pinv(cov)
        # Normalize per-layer scores using clean validation mean/std
        val_d = _min_mahalanobis(f_val, means, prec)
        layer_models.append((means, prec, float(val_d.mean()), float(val_d.std() + 1e-6)))

    def score_fn(x: torch.Tensor) -> np.ndarray:
        feats = _extract_hidden_pooled(model, layers, x, device)
        z_sum = np.zeros(x.size(0), dtype=np.float64)
        for f_x, (means, prec, mu_d, sd_d) in zip(feats, layer_models):
            d = _min_mahalanobis(f_x, means, prec)
            z_sum += (d - mu_d) / sd_d
        return z_sum / max(len(layer_models), 1)

    return score_fn


def _min_mahalanobis(feats: np.ndarray, means: Dict[int, np.ndarray], prec: np.ndarray) -> np.ndarray:
    dists = []
    for _, mu in means.items():
        diff = feats - mu
        d = np.einsum("ij,jk,ik->i", diff, prec, diff)
        dists.append(d)
    return np.min(np.stack(dists, axis=1), axis=1)


# ---------------------------------------------------------------------------
# Defense 5: Denoised Feature-Space Discrepancy (MagNet / Purification Check)
# ---------------------------------------------------------------------------

def build_denoise_phi_discrepancy_scorer(
    pipeline: SafetyNetFeaturePipeline,
) -> Callable[[torch.Tensor], np.ndarray]:
    def score_fn(x: torch.Tensor) -> np.ndarray:
        raw = extract_raw_phi_preds_ratios(pipeline, x, batch_size=128)["phi"]
        x_blur = gaussian_blur_3x3(x, sigma=0.85)
        blur = extract_raw_phi_preds_ratios(pipeline, x_blur, batch_size=128)["phi"]
        x_med = median_filter_3x3(x)
        med = extract_raw_phi_preds_ratios(pipeline, x_med, batch_size=128)["phi"]
        d_blur = (raw - blur).norm(p=2, dim=1).numpy()
        d_med = (raw - med).norm(p=2, dim=1).numpy()
        return np.maximum(d_blur, d_med)

    return score_fn


# ---------------------------------------------------------------------------
# Defense 6: Private Random Projection + Local RBF-SVM on phi(x)
# ---------------------------------------------------------------------------

def build_private_random_proj_svm_scorer(
    pipeline: SafetyNetFeaturePipeline,
    x_val_clean: torch.Tensor,
    y_val_clean: torch.Tensor,
    seed: int = 303,
) -> Callable[[torch.Tensor], np.ndarray]:
    """
    Victim projects phi(x) through a private random Gaussian matrix R_v (keeping dim m//2)
    and fits a lightweight one-class-like binary RBF-SVM against Gaussian-perturbed negatives.
    """
    val_out = extract_raw_phi_preds_ratios(pipeline, x_val_clean, batch_size=128)
    phi_val = val_out["phi"].numpy()
    y_np = y_val_clean.numpy()
    rng = np.random.default_rng(seed)
    m = phi_val.shape[1]
    d_proj = max(16, m // 2)
    proj = rng.normal(0.0, 1.0 / np.sqrt(d_proj), size=(m, d_proj))

    z_val = phi_val @ proj
    svms: Dict[int, SVC] = {}
    for c in range(10):
        pos = z_val[y_np == c]
        if pos.shape[0] < 5:
            continue
        # Simple negative pool: other classes + small feature noise
        neg_other = z_val[y_np != c]
        idx_neg = rng.choice(neg_other.shape[0], size=min(len(pos) * 2, neg_other.shape[0]), replace=False)
        neg = neg_other[idx_neg]
        X_tr = np.vstack([pos, neg])
        y_tr = np.concatenate([np.ones(len(pos)), np.zeros(len(neg))])
        clf = SVC(kernel="rbf", C=1.0, gamma="scale")
        clf.fit(X_tr, y_tr)
        svms[c] = clf

    def score_fn(x: torch.Tensor) -> np.ndarray:
        out = extract_raw_phi_preds_ratios(pipeline, x, batch_size=128)
        z = out["phi"].numpy() @ proj
        preds = out["preds"].numpy()
        scores = np.zeros(z.shape[0], dtype=np.float64)
        for c, clf in svms.items():
            idx = np.where(preds == c)[0]
            if idx.size > 0:
                # Negate decision_function so higher = more anomalous
                scores[idx] = -clf.decision_function(z[idx])
        return scores

    return score_fn


# ---------------------------------------------------------------------------
# Main Screening Runner
# ---------------------------------------------------------------------------

def run_defense_screening(
    dataset: str,
    arch: str,
    data_dir: str = "./data",
    phase1_dir: str = "./checkpoints/phase1",
    phase4_dir: str = "./checkpoints/phase4",
    midpoint_dir: str = "./checkpoints/midpoint",
    output_dir: str = "./checkpoints/phase5",
    pgd_steps: int = 40,
    max_eval_samples: int = 128,
    val_samples: int = 800,
    num_source_nodes: int = 2,
    eps_int: int = 8,
    seed: int = 42,
) -> Dict:
    set_global_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tag = f"{arch.lower()}_{dataset.lower()}"
    eps_val = float(eps_int) / 255.0

    p1_ckpt = Path(phase1_dir) / f"{tag}_phase1.pt"
    p4_ckpt = Path(phase4_dir) / f"{tag}_phase4_gossip.pt"
    mp_ckpt = Path(midpoint_dir) / f"{tag}_midpoint_swarm.pt"
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    _log(f"[Screen] Loading Phase 1 & Phase 4 checkpoints for {tag} on {device}...")
    pipeline, base_svms_by_k, _, ckpt_target_frr = load_phase1_and_phase4_state(
        p1_ckpt, p4_ckpt, mp_ckpt, arch=arch, device=device
    )
    target_frr = float(ckpt_target_frr) if ckpt_target_frr is not None else (
        0.0722 if dataset.lower() == "cifar10" else 0.0650
    )

    _, _, test_loader = build_dataloaders(
        dataset=dataset, data_dir=data_dir, batch_size=128, num_workers=0, download=True
    )
    x_val, y_val, x_eval, y_eval = split_val_and_test_from_loader(
        test_loader, val_samples=val_samples, eval_samples=max_eval_samples
    )

    # Filter validation set to correctly classified clean samples for calibration
    val_raw = extract_raw_phi_preds_ratios(pipeline, x_val, batch_size=128)
    val_corr_mask = val_raw["preds"].eq(y_val)
    x_val_corr = x_val[val_corr_mask]
    y_val_corr = y_val[val_corr_mask]

    eval_raw = extract_raw_phi_preds_ratios(pipeline, x_eval, batch_size=128)
    clean_correct_mask = eval_raw["preds"].eq(y_eval).numpy()

    all_node_ids = sorted(base_svms_by_k[4].keys())
    source_nodes = all_node_ids[: min(num_source_nodes, len(all_node_ids))]
    victim_ref_id = all_node_ids[-1]
    base_thresh_q4 = pipeline.quantizers[4].thresholds.detach().cpu().clone()
    pgd_batch_size = 64 if arch.lower().startswith("vgg") else 128

    # Step 1: Craft Type II-Local BPDA adversarial examples ONCE per source node
    _log(
        f"[Screen] Crafting BPDA attacks (eps={eps_int}/255, T={pgd_steps}, "
        f"N_eval={max_eval_samples}, {len(source_nodes)} sources)..."
    )
    crafted_by_source: List[Dict] = []
    for sid in source_nodes:
        t0 = time.time()
        src_svm = base_svms_by_k[4][sid]
        adv_l = []
        for i in range(0, x_eval.size(0), pgd_batch_size):
            bx = x_eval[i : i + pgd_batch_size]
            by = y_eval[i : i + pgd_batch_size]
            adv_b, _ = bpda_pgd_attack_single_detector(
                pipeline=pipeline,
                svm=src_svm,
                images_norm=bx,
                true_labels=by,
                dataset=dataset,
                k=4,
                eps=eps_val,
                tau=10.0,
                num_steps=pgd_steps,
                quant_thresholds_override=base_thresh_q4,
                seed=seed + sid + i,
            )
            adv_l.append(adv_b.cpu())
        x_adv = torch.cat(adv_l, dim=0)
        adv_raw = extract_raw_phi_preds_ratios(pipeline, x_adv, batch_size=128)
        _, src_accepted = score_phase4_svm_anomaly(
            src_svm, adv_raw["phi"], adv_raw["preds"], adv_raw["ratios"], base_thresh_q4
        )
        fooled_clf = adv_raw["preds"].ne(y_eval).numpy()
        src_evaded = fooled_clf & src_accepted
        _log(
            f"  -> Source node {sid}: crafted in {time.time()-t0:.1f}s | "
            f"source evasion rate = {src_evaded.mean()*100:.2f}%"
        )
        crafted_by_source.append(
            {
                "sid": sid,
                "x_adv": x_adv,
                "adv_raw": adv_raw,
                "fooled_clf": fooled_clf,
                "src_evaded": src_evaded,
            }
        )

    # Step 2: Build candidate victim-side scorers (calibrated strictly on clean x_val_corr)
    _log(f"[Screen] Fitting & calibrating 6 candidate defenses (target FRR={target_frr*100:.2f}%)...")
    scorers: Dict[str, Callable[[torch.Tensor], np.ndarray]] = {}

    # 0. Control: unmodified Phase 4 victim SVM
    victim_svm = base_svms_by_k[4][victim_ref_id]
    scorers["0_baseline_gossip_svm"] = lambda x: score_phase4_svm_anomaly(
        victim_svm,
        *tuple(extract_raw_phi_preds_ratios(pipeline, x, batch_size=128)[k] for k in ("phi", "preds", "ratios")),
        base_thresh_q4,
    )[0]

    # 1. Feature Squeezing (Xu et al., NDSS 2018)
    scorers["1_feature_squeezing"] = build_feature_squeezing_scorer(
        pipeline.model, x_val_corr, device
    )

    # 2. The Odds Are Odd / Gaussian Noise Consistency (Roth et al., ICML 2019)
    scorers["2_odds_noise_consistency"] = build_odds_noise_scorer(
        pipeline.model, x_val_corr, device, num_draws=16, noise_scale_frac=0.08, seed=seed + 101
    )

    # 3. Private Input Random Pad/Crop Consistency (Xie et al., ICLR 2018)
    scorers["3_input_random_pad_crop"] = build_random_pad_crop_scorer(
        pipeline.model, device, num_draws=8, pad=3, seed=seed + 202
    )

    # 4. Private Hidden-Layer Mahalanobis (Lee et al., NeurIPS 2018)
    scorers["4_hidden_layer_mahalanobis"] = build_hidden_layer_mahalanobis_scorer(
        pipeline.model, x_val_corr, y_val_corr, device
    )

    # 5. Denoised Feature-Space Discrepancy (MagNet / Purification)
    scorers["5_denoise_phi_discrepancy"] = build_denoise_phi_discrepancy_scorer(pipeline)

    # 6. Private Random Projection + Local RBF-SVM
    scorers["6_private_random_proj_svm"] = build_private_random_proj_svm_scorer(
        pipeline, x_val_corr, y_val_corr, seed=seed + 303
    )

    # Step 3: Evaluate every defense across all crafted source batches
    results: Dict[str, Dict] = {}
    _log("\n" + "=" * 92)
    _log(
        f"{'Defense':<28} | {'Clean FRR':>9} | {'Eff Acc':>8} | "
        f"{'Transfer':>9} | {'TDR@5%':>8} | {'AUROC':>7} | {'Time':>6}"
    )
    _log("-" * 92)

    for name, score_fn in scorers.items():
        t0 = time.time()
        val_scores = score_fn(x_val_corr)
        tau = calibrate_anomaly_threshold(val_scores, target_frr)
        clean_eval_scores = score_fn(x_eval)

        per_src = []
        for item in crafted_by_source:
            adv_scores = score_fn(item["x_adv"])
            m = evaluate_detector_scores(
                clean_eval_scores=clean_eval_scores,
                adv_eval_scores=adv_scores,
                tau=tau,
                clean_correct_mask=clean_correct_mask,
                adv_fooled_victim_clf_mask=item["fooled_clf"],
                source_evaded_mask=item["src_evaded"],
            )
            per_src.append(m)

        agg = {
            "clean_frr_pct": round(float(np.mean([r["clean_frr_pct"] for r in per_src])), 2),
            "effective_clean_acc_pct": round(
                float(np.mean([r["effective_clean_acc_pct"] for r in per_src])), 2
            ),
            "cond_transfer_pct": round(float(np.mean([r["cond_transfer_pct"] for r in per_src])), 2),
            "tdr_at_5pct_fpr_pct": round(
                float(np.mean([r["tdr_at_5pct_fpr_pct"] for r in per_src])), 2
            ),
            "auroc": round(float(np.mean([r["auroc"] for r in per_src])), 4),
            "runtime_sec": round(time.time() - t0, 1),
        }
        results[name] = agg
        _log(
            f"{name:<28} | {agg['clean_frr_pct']:>8.2f}% | {agg['effective_clean_acc_pct']:>7.2f}% | "
            f"{agg['cond_transfer_pct']:>8.2f}% | {agg['tdr_at_5pct_fpr_pct']:>7.2f}% | "
            f"{agg['auroc']:>7.4f} | {agg['runtime_sec']:>5.1f}s"
        )

    _log("=" * 92)

    out_json = out_dir / f"defense_screening_{tag}_eps{eps_int}.json"
    payload = {
        "tag": tag,
        "arch": arch,
        "dataset": dataset,
        "eps": f"{eps_int}/255",
        "pgd_steps": pgd_steps,
        "max_eval_samples": max_eval_samples,
        "val_samples": val_samples,
        "num_source_nodes": len(source_nodes),
        "target_frr_pct": round(target_frr * 100.0, 2),
        "results": results,
    }
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    _log(f"[Screen] Saved screening summary to {out_json}")

    pipeline.close()
    return payload


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Rapidly screen 6 candidate victim-side defenses against Phase 5 BPDA transferability."
    )
    parser.add_argument("--dataset", type=str, default="cifar10", choices=["cifar10", "svhn"])
    parser.add_argument("--arch", type=str, default="resnet20", choices=["resnet20", "vgg16_bn"])
    parser.add_argument("--data-dir", type=str, default="./data")
    parser.add_argument("--phase1-dir", type=str, default="./checkpoints/phase1")
    parser.add_argument("--phase4-dir", type=str, default="./checkpoints/phase4")
    parser.add_argument("--midpoint-dir", type=str, default="./checkpoints/midpoint")
    parser.add_argument("--output-dir", type=str, default="./checkpoints/phase5")
    parser.add_argument("--pgd-steps", type=int, default=40)
    parser.add_argument("--max-eval-samples", type=int, default=128)
    parser.add_argument("--val-samples", type=int, default=800)
    parser.add_argument("--num-source-nodes", type=int, default=2)
    parser.add_argument("--eps-int", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_defense_screening(
        dataset=args.dataset,
        arch=args.arch,
        data_dir=args.data_dir,
        phase1_dir=args.phase1_dir,
        phase4_dir=args.phase4_dir,
        midpoint_dir=args.midpoint_dir,
        output_dir=args.output_dir,
        pgd_steps=args.pgd_steps,
        max_eval_samples=args.max_eval_samples,
        val_samples=args.val_samples,
        num_source_nodes=args.num_source_nodes,
        eps_int=args.eps_int,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()