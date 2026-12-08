#!/usr/bin/env python3
"""
attacks_type2_bpda.py — Reusable Type II BPDA Sigmoid-Surrogate Attacks (Phases 3–5)
====================================================================================
Course: CSCI 6960 — Security and Privacy in Machine Learning (Fall 2026)
Author: Lorenzo Carta (cartal@rpi.edu, RCS ID: cartal)

Implements the Type II Adaptive White-Box Attacks (Athalye et al., ICML 2018;
Tramer et al., NeurIPS 2020) specified in Sections 2.2, 4.2, and 5.1(4):

1. Custom PyTorch Autograd Function (`BPDASigmoidQuantizerFn`):
   - Forward pass: Exact k-level threshold quantization (Equation 1):
         Q_k(z) = sum_{j=1}^{k-1} I(z >= t_j) in {0, 1, ..., k-1}^m
   - Backward pass: Temperature-scaled sigmoid-staircase surrogate (Equation 3):
         tilde{Q}_k(z) = sum_{j=1}^{k-1} sigma(tau * (z - t_j)),
         d tilde{Q}_k(z) / dz = sum_{j=1}^{k-1} tau * sigma(u_j) * (1 - sigma(u_j))
     for tau in {5, 10, 20}.

2. Joint Constrained PGD Optimization (Equation 4):
   Solves the T=100-step l_inf PGD problem (step size alpha_step = eps / 10,
   eps in {2/255, 4/255, 8/255}):
       min_{||delta||_inf <= eps}
           L_CE(f_theta(x + delta), y_targ)
           + lambda_1 * max(0, tau_SVM - S_SVM^{(y_targ)}(tilde{Q}_k(phi(x + delta))))
           + lambda_2 * max(0, p_(2)(x + delta) / p_(1)(x + delta) - 0.20)

3. Adversary Tiers & Cross-Node Transferability:
   - Centralized Type II BPDA (white-box against centralized IID SafetyNet)
   - Type II-Local (compromises single peer node u in V; evaluates local evasion
     on node u AND cross-node transferability to distinct victim peer nodes v != u)
   - Type II-Global (omniscient P2P adversary optimizing against the ensemble average
     of peer detectors across the Swarm).
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from attacks_type1 import denormalize, get_norm_tensors, normalize
from safetynet_core import SafetyNetFeaturePipeline
from safetynet_svm import (
    PerClassRBFSVM,
    compute_detection_metrics,
    compute_safetynet_anomaly_score,
)


# =============================================================================
# 1. Custom PyTorch Autograd Function: BPDA Sigmoid-Staircase Surrogate (Eq. 3)
# =============================================================================

class BPDASigmoidQuantizerFn(torch.autograd.Function):
    """
    Backward Pass Differentiable Approximation (BPDA) for SafetyNet's k-level
    ReLU activation quantizer Q_k(z):
      - Forward pass: exact discrete step quantization Q_k(z) = sum_{j=1}^{k-1} I(z >= t_j)
      - Backward pass: derivative of temperature-scaled sigmoid staircase
        tilde{Q}_k(z) = sum_{j=1}^{k-1} sigma(tau * (z - t_j) / scale)
    """

    @staticmethod
    def forward(
        ctx,
        z: torch.Tensor,
        thresholds: torch.Tensor,
        tau: float = 10.0,
    ) -> torch.Tensor:
        # z: (B, m), thresholds: (k-1, m) or (k-1, 1)
        t = thresholds.to(device=z.device, dtype=z.dtype)
        ctx.save_for_backward(z, t)
        ctx.tau = float(tau)
        indicators = (z.unsqueeze(1) >= t.unsqueeze(0)).to(z.dtype)
        return indicators.sum(dim=1)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> Tuple[torch.Tensor, None, None]:
        z, t = ctx.saved_tensors
        tau = ctx.tau

        # Normalize (z - t_j) by per-channel median threshold scale so tau in {5, 10, 20}
        # produces consistent, non-vanishing sigmoid slopes across ResNet-20 and VGG-16-BN
        scale = t.mean(dim=0, keepdim=True).clamp_min(0.05).unsqueeze(0)  # (1, 1, m)
        u = tau * (z.unsqueeze(1) - t.unsqueeze(0)) / scale               # (B, k-1, m)
        u = u.clamp(-30.0, 30.0)
        sig = torch.sigmoid(u)
        # Derivative d tilde{Q}_k / dz summed over j = 1, ..., k-1
        d_q_dz = (tau / scale) * sig * (1.0 - sig)
        slope = d_q_dz.sum(dim=1)  # (B, m)

        grad_z = grad_output * slope
        return grad_z, None, None


def bpda_quantize(
    z: torch.Tensor,
    thresholds: torch.Tensor,
    tau: float = 10.0,
) -> torch.Tensor:
    """Applies `BPDASigmoidQuantizerFn` with exact forward Q_k and sigmoid backward."""
    return BPDASigmoidQuantizerFn.apply(z, thresholds, float(tau))


def smooth_surrogate_quantize(
    z: torch.Tensor,
    thresholds: torch.Tensor,
    tau: float = 10.0,
) -> torch.Tensor:
    """
    Pure smooth sigmoid-staircase surrogate tilde{Q}_k(z) (Equation 3) used in the
    continuous auxiliary PGD loss term alongside straight-through BPDA.
    """
    t = thresholds.to(device=z.device, dtype=z.dtype)
    scale = t.mean(dim=0, keepdim=True).clamp_min(0.05).unsqueeze(0)
    u = (float(tau) * (z.unsqueeze(1) - t.unsqueeze(0)) / scale).clamp(-30.0, 30.0)
    return torch.sigmoid(u).sum(dim=1)


# =============================================================================
# 2. Helper: Select Most Plausible Adversarial Target Class y_targ != y
# =============================================================================

@torch.no_grad()
def select_adversarial_target_classes(
    model: nn.Module,
    images_norm: torch.Tensor,
    true_labels: torch.Tensor,
) -> torch.Tensor:
    """
    Selects the runner-up (most likely non-true) class y_targ = argmax_{c != y} f_theta(x)_c
    for each input sample x so Equation (4) drives the sample into class y_targ's
    decision region and class y_targ's RBF-SVM acceptance manifold.
    """
    model.eval()
    logits = model(images_norm)
    masked_logits = logits.clone()
    batch_idx = torch.arange(logits.size(0), device=logits.device)
    masked_logits[batch_idx, true_labels] = -1e9
    return masked_logits.argmax(dim=-1)


def compute_smooth_ratio_penalty(
    logits: torch.Tensor,
    y_targ: torch.Tensor,
    ratio_margin: float = 0.20,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Computes:
      1. Exact top-2 softmax probability ratio R(x) = p_(2)(x) / p_(1)(x)
      2. Differentiable confidence-ratio penalty max(0, R_targ(x) - 0.20) from Eq. (4)
         where R_targ(x) = (max_{c != y_targ} p_c(x)) / p_{y_targ}(x), driving
         p_{y_targ}(x) to dominate all other classes by > 5x (R < 0.20 < tau_R=0.25).
    """
    probs = F.softmax(logits, dim=-1)
    top2_vals, _ = torch.topk(probs, k=2, dim=-1, largest=True, sorted=True)
    exact_ratio = top2_vals[:, 1] / top2_vals[:, 0].clamp_min(1e-12)

    batch_idx = torch.arange(logits.size(0), device=logits.device)
    p_targ = probs[batch_idx, y_targ].clamp_min(1e-8)

    other_probs = probs.clone()
    other_probs[batch_idx, y_targ] = -1.0
    p_max_other = other_probs.max(dim=-1)[0].clamp_min(0.0)

    smooth_ratio = (p_max_other / p_targ).clamp(0.0, 5.0)
    ratio_loss_per_sample = F.relu(smooth_ratio - ratio_margin)
    return exact_ratio, ratio_loss_per_sample


# =============================================================================
# 3. Type II-Local & Centralized Single-Detector Adaptive BPDA PGD (Eq. 4)
# =============================================================================

def bpda_pgd_attack_single_detector(
    pipeline: SafetyNetFeaturePipeline,
    svm: PerClassRBFSVM,
    images_norm: torch.Tensor,
    true_labels: torch.Tensor,
    dataset: str = "cifar10",
    k: int = 4,
    eps: float = 8.0 / 255.0,
    tau: float = 10.0,
    num_steps: int = 100,
    lambda_1: float = 2.5,
    lambda_2: float = 1.5,
    quant_thresholds_override: Optional[torch.Tensor] = None,
    seed: int = 42,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Executes T-step Projected Gradient Descent (PGD) solving Equation (4) against
    a single white-box target detector (Centralized SafetyNet or Compromised Peer
    Node u in Type II-Local):
        min_{||delta||_inf <= eps}
            L_CE(f_theta(x + delta), y_targ)
            + lambda_1 * max(0, tau_SVM - S_SVM^{(y_targ)}(tilde{Q}_k(phi(x + delta))))
            + lambda_2 * max(0, p_(2)(x + delta) / p_(1)(x + delta) - 0.20)
    with step size alpha_step = eps / 10.

    Tracks the best iterate per sample across the T steps so successful discrete
    quantization threshold crossings are never lost to final-step PGD oscillation.
    """
    device = pipeline.device
    model = pipeline.model
    model.eval()

    mean, std = get_norm_tensors(dataset, device)
    images_norm = images_norm.to(device)
    true_labels = true_labels.to(device)
    batch_size = images_norm.size(0)

    x0_pixel = denormalize(images_norm.detach(), mean, std)
    y_targ = select_adversarial_target_classes(model, images_norm, true_labels)

    if quant_thresholds_override is not None:
        thresholds = quant_thresholds_override.to(device)
    else:
        thresholds = pipeline.quantizers[k].thresholds.to(device)

    tau_svm_targ = torch.tensor(
        [svm.torch_params[int(c)].threshold for c in y_targ.tolist()],
        dtype=torch.float32,
        device=device,
    )
    eff_tau_r = float(svm.calibrated_tau_r)

    alpha_step = max(eps / 10.0, 1e-4)
    gen = torch.Generator(device=device).manual_seed(seed)
    init_noise = torch.empty_like(x0_pixel).uniform_(-0.25 * eps, 0.25 * eps, generator=gen)
    x_adv = (x0_pixel + init_noise).clamp(0.0, 1.0).detach()

    # Best-iterate tracking across PGD steps
    best_x_adv = x_adv.clone()
    best_evaded = torch.zeros(batch_size, dtype=torch.bool, device=device)
    best_Misclassified = torch.zeros(batch_size, dtype=torch.bool, device=device)
    best_anomaly_score = torch.full((batch_size,), float("inf"), device=device)

    prev_detach = pipeline.extractor.detach
    pipeline.extractor.detach = False

    try:
        for _ in range(max(1, num_steps)):
            x_adv.requires_grad_(True)
            x_norm = normalize(x_adv, mean, std)
            logits = model(x_norm)
            phi = pipeline.extractor.features  # Differentiable (B, m)

            # 1. Exact forward quantization + BPDA backward surrogate (Eq. 3)
            q_bpda = bpda_quantize(phi, thresholds, tau=tau)
            q_smooth = smooth_surrogate_quantize(phi, thresholds, tau=tau)
            # Blend 50% straight-through BPDA + 50% smooth surrogate for stable kernel gradients
            q_for_svm = 0.5 * q_bpda + 0.5 * q_smooth

            svm_scores_targ = svm.decision_function_torch(q_for_svm, y_targ)

            # Update best-iterate tracker using exact discrete forward pass
            with torch.no_grad():
                preds_cur = logits.argmax(dim=-1)
                mis_cur = ~preds_cur.eq(true_labels)
                q_exact = q_bpda.detach()
                svm_scores_exact = svm.decision_function_torch(q_exact, preds_cur)
                tau_cur = torch.tensor(
                    [svm.torch_params[int(c)].threshold for c in preds_cur.tolist()],
                    dtype=torch.float32,
                    device=device,
                )
                exact_ratio_cur, _ = compute_smooth_ratio_penalty(logits.detach(), y_targ)
                rej_cur, anom_cur = compute_safetynet_anomaly_score(
                    svm_scores_exact, tau_cur, exact_ratio_cur, tau_r=eff_tau_r
                )
                evaded_cur = mis_cur & (~rej_cur)

                # Priority 1: Sample achieves full evasion (misclassified AND accepted by SafetyNet)
                # Priority 2: Sample is misclassified with lower composite anomaly score
                # Priority 3: Sample has lower composite anomaly score
                improve = (
                    (evaded_cur & (~best_evaded))
                    | (evaded_cur & best_evaded & (anom_cur < best_anomaly_score))
                    | ((~best_evaded) & mis_cur & (~best_Misclassified))
                    | ((~best_evaded) & (mis_cur == best_Misclassified) & (anom_cur < best_anomaly_score))
                )
                if bool(improve.any().item()):
                    best_x_adv[improve] = x_adv.detach()[improve]
                    best_evaded = best_evaded | evaded_cur
                    best_Misclassified = best_Misclassified | mis_cur
                    best_anomaly_score = torch.where(improve, anom_cur, best_anomaly_score)

            # 2. Compute Joint Optimization Objective (Equation 4)
            # Targeted cross-entropy + non-saturating logit margin loss
            ce_loss = F.cross_entropy(logits, y_targ, reduction="none")
            batch_idx = torch.arange(batch_size, device=device)
            z_true = logits[batch_idx, true_labels]
            z_targ = logits[batch_idx, y_targ]
            cw_margin = F.relu(z_true - z_targ + 0.5)
            cls_loss = ce_loss + 0.5 * cw_margin

            # SVM hinge penalty: max(0, tau_SVM + margin - S_SVM^{(y_targ)}(tilde{Q}_k(phi)))
            svm_hinge = F.relu((tau_svm_targ + 0.15) - svm_scores_targ)

            # Top-2 confidence ratio penalty: max(0, p_(2)/p_(1) - 0.20)
            _, ratio_hinge = compute_smooth_ratio_penalty(logits, y_targ, ratio_margin=0.20)

            total_loss = (cls_loss + lambda_1 * svm_hinge + lambda_2 * ratio_hinge).sum()
            grad = torch.autograd.grad(
                total_loss, x_adv, retain_graph=False, create_graph=False
            )[0]

            # Normalize gradient if any sample has ultra-small gradient magnitude
            grad_sign = grad.sign()
            x_next = x_adv.detach() - alpha_step * grad_sign
            delta = (x_next - x0_pixel).clamp(-eps, eps)
            x_adv = (x0_pixel + delta).clamp(0.0, 1.0).detach()
    finally:
        pipeline.extractor.detach = prev_detach

    linf_norms = (best_x_adv - x0_pixel).abs().flatten(1).max(dim=1)[0]
    adv_images_norm = normalize(best_x_adv, mean, std)
    return adv_images_norm, linf_norms


# =============================================================================
# 4. Type II-Global (Omniscient P2P Ensemble Adaptive Attack)
# =============================================================================

def bpda_pgd_attack_global_ensemble(
    pipeline: SafetyNetFeaturePipeline,
    ensemble_svms: Sequence[PerClassRBFSVM],
    images_norm: torch.Tensor,
    true_labels: torch.Tensor,
    dataset: str = "cifar10",
    k: int = 4,
    eps: float = 8.0 / 255.0,
    tau: float = 10.0,
    num_steps: int = 100,
    lambda_1: float = 2.5,
    lambda_2: float = 1.5,
    ensemble_thresholds_list: Optional[Sequence[torch.Tensor]] = None,
    seed: int = 42,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Type II-Global (Omniscient P2P Adaptive Adversary — Section 2.2.3):
    Observes P2P traffic across the Swarm and optimizes perturbations against
    the ensemble average of peer detector manifolds within an l_inf budget
    eps in {2/255, 4/255, 8/255} over T=100 PGD steps (alpha_step = eps / 10).
    """
    device = pipeline.device
    model = pipeline.model
    model.eval()

    mean, std = get_norm_tensors(dataset, device)
    images_norm = images_norm.to(device)
    true_labels = true_labels.to(device)
    batch_size = images_norm.size(0)

    x0_pixel = denormalize(images_norm.detach(), mean, std)
    y_targ = select_adversarial_target_classes(model, images_norm, true_labels)

    default_thresh = pipeline.quantizers[k].thresholds.to(device)
    num_ens = len(ensemble_svms)
    if ensemble_thresholds_list is not None and len(ensemble_thresholds_list) == num_ens:
        thresh_list = [t.to(device) for t in ensemble_thresholds_list]
    else:
        thresh_list = [default_thresh for _ in range(num_ens)]

    tau_svm_per_node = [
        torch.tensor(
            [svm.torch_params[int(c)].threshold for c in y_targ.tolist()],
            dtype=torch.float32,
            device=device,
        )
        for svm in ensemble_svms
    ]
    mean_tau_r = float(np.mean([svm.calibrated_tau_r for svm in ensemble_svms]))

    alpha_step = max(eps / 10.0, 1e-4)
    gen = torch.Generator(device=device).manual_seed(seed + 77)
    init_noise = torch.empty_like(x0_pixel).uniform_(-0.25 * eps, 0.25 * eps, generator=gen)
    x_adv = (x0_pixel + init_noise).clamp(0.0, 1.0).detach()

    best_x_adv = x_adv.clone()
    best_evaded = torch.zeros(batch_size, dtype=torch.bool, device=device)
    best_misclassified = torch.zeros(batch_size, dtype=torch.bool, device=device)
    best_anomaly_score = torch.full((batch_size,), float("inf"), device=device)

    prev_detach = pipeline.extractor.detach
    pipeline.extractor.detach = False

    try:
        for _ in range(max(1, num_steps)):
            x_adv.requires_grad_(True)
            x_norm = normalize(x_adv, mean, std)
            logits = model(x_norm)
            phi = pipeline.extractor.features

            # Ensemble average of SVM hinge losses across peer nodes
            svm_hinge_accum = torch.zeros(batch_size, dtype=torch.float32, device=device)
            exact_margin_accum = torch.zeros(batch_size, dtype=torch.float32, device=device)

            for idx_m, svm_m in enumerate(ensemble_svms):
                t_m = thresh_list[idx_m]
                q_bpda_m = bpda_quantize(phi, t_m, tau=tau)
                q_smooth_m = smooth_surrogate_quantize(phi, t_m, tau=tau)
                q_blend_m = 0.5 * q_bpda_m + 0.5 * q_smooth_m

                scores_m = svm_m.decision_function_torch(q_blend_m, y_targ)
                tau_m = tau_svm_per_node[idx_m]
                svm_hinge_accum = svm_hinge_accum + F.relu((tau_m + 0.15) - scores_m)

                with torch.no_grad():
                    scores_exact_m = svm_m.decision_function_torch(q_bpda_m.detach(), y_targ)
                    exact_margin_accum = exact_margin_accum + (tau_m - scores_exact_m)

            svm_hinge_mean = svm_hinge_accum / max(1, num_ens)
            exact_margin_mean = exact_margin_accum / max(1, num_ens)

            with torch.no_grad():
                preds_cur = logits.argmax(dim=-1)
                mis_cur = ~preds_cur.eq(true_labels)
                exact_ratio_cur, _ = compute_smooth_ratio_penalty(logits.detach(), y_targ)
                gate_margin_cur = 0.25 * (exact_ratio_cur - mean_tau_r) / max(1e-6, mean_tau_r)
                anom_cur = exact_margin_mean + torch.clamp(gate_margin_cur, min=0.0)
                evaded_cur = mis_cur & (exact_ratio_cur < mean_tau_r) & (exact_margin_mean <= 0.0)

                improve = (
                    (evaded_cur & (~best_evaded))
                    | (evaded_cur & best_evaded & (anom_cur < best_anomaly_score))
                    | ((~best_evaded) & mis_cur & (~best_misclassified))
                    | ((~best_evaded) & (mis_cur == best_misclassified) & (anom_cur < best_anomaly_score))
                )
                if bool(improve.any().item()):
                    best_x_adv[improve] = x_adv.detach()[improve]
                    best_evaded = best_evaded | evaded_cur
                    best_misclassified = best_misclassified | mis_cur
                    best_anomaly_score = torch.where(improve, anom_cur, best_anomaly_score)

            ce_loss = F.cross_entropy(logits, y_targ, reduction="none")
            batch_idx = torch.arange(batch_size, device=device)
            z_true = logits[batch_idx, true_labels]
            z_targ = logits[batch_idx, y_targ]
            cw_margin = F.relu(z_true - z_targ + 0.5)
            cls_loss = ce_loss + 0.5 * cw_margin

            _, ratio_hinge = compute_smooth_ratio_penalty(logits, y_targ, ratio_margin=0.20)
            total_loss = (cls_loss + lambda_1 * svm_hinge_mean + lambda_2 * ratio_hinge).sum()

            grad = torch.autograd.grad(
                total_loss, x_adv, retain_graph=False, create_graph=False
            )[0]
            x_next = x_adv.detach() - alpha_step * grad.sign()
            delta = (x_next - x0_pixel).clamp(-eps, eps)
            x_adv = (x0_pixel + delta).clamp(0.0, 1.0).detach()
    finally:
        pipeline.extractor.detach = prev_detach

    linf_norms = (best_x_adv - x0_pixel).abs().flatten(1).max(dim=1)[0]
    adv_images_norm = normalize(best_x_adv, mean, std)
    return adv_images_norm, linf_norms


# =============================================================================
# 5. Detector & Cross-Node Transferability Evaluation Utilities
# =============================================================================

@torch.no_grad()
def evaluate_adaptive_attack_on_detector(
    pipeline: SafetyNetFeaturePipeline,
    svm: PerClassRBFSVM,
    x_clean: torch.Tensor,
    x_adv: torch.Tensor,
    y_true: torch.Tensor,
    mean_norm: float,
    k: int = 4,
    quant_thresholds_override: Optional[torch.Tensor] = None,
    batch_size: int = 128,
) -> Tuple[Dict[str, float], np.ndarray]:
    """
    Evaluates an adaptive perturbation tensor `x_adv` against a specific detector
    `(pipeline, svm)`, returning:
      - `metrics`: dictionary with all Section 4.3 metrics + `adaptive_evasion_success_rate_pct`
        (percentage of clean-correct inputs where x_adv simultaneously misclassifies AND
        passes both the ratio gate and the per-class RBF-SVM)
      - `evaded_mask`: boolean numpy array of shape (N,) indicating per-sample full evasion
    """
    device = pipeline.device
    orig_thresh = pipeline.quantizers[k].thresholds.clone()
    if quant_thresholds_override is not None:
        pipeline.quantizers[k].thresholds.copy_(quant_thresholds_override.to(device))

    try:
        def _inspect(x_t: torch.Tensor) -> Dict[str, torch.Tensor]:
            preds_l, ratios_l, q_l = [], [], []
            for i in range(0, x_t.size(0), batch_size):
                b = x_t[i : i + batch_size].to(device)
                out = pipeline.forward_inspect(b)
                preds_l.append(out["pred_class"].cpu())
                ratios_l.append(out["ratio"].cpu())
                q_l.append(out[f"q_{k}"].cpu())
            return {
                "preds": torch.cat(preds_l, dim=0),
                "ratios": torch.cat(ratios_l, dim=0),
                "q": torch.cat(q_l, dim=0),
            }

        c_out = _inspect(x_clean)
        a_out = _inspect(x_adv)
    finally:
        if quant_thresholds_override is not None:
            pipeline.quantizers[k].thresholds.copy_(orig_thresh)

    eff_tau_r = float(svm.calibrated_tau_r)

    svm_scores_c = svm.decision_function_torch(c_out["q"], c_out["preds"])
    tau_c = torch.tensor(
        [svm.torch_params[int(c)].threshold for c in c_out["preds"].tolist()],
        dtype=torch.float32,
    )
    clean_rej_t, clean_anom_t = compute_safetynet_anomaly_score(
        svm_scores_c, tau_c, c_out["ratios"], tau_r=eff_tau_r
    )

    svm_scores_a = svm.decision_function_torch(a_out["q"], a_out["preds"])
    tau_a = torch.tensor(
        [svm.torch_params[int(c)].threshold for c in a_out["preds"].tolist()],
        dtype=torch.float32,
    )
    adv_rej_t, adv_anom_t = compute_safetynet_anomaly_score(
        svm_scores_a, tau_a, a_out["ratios"], tau_r=eff_tau_r
    )

    clean_correct_np = c_out["preds"].eq(y_true.cpu()).numpy()
    adv_correct_np = a_out["preds"].eq(y_true.cpu()).numpy()
    clean_rej_np = clean_rej_t.numpy()
    adv_rej_np = adv_rej_t.numpy()

    metrics = compute_detection_metrics(
        clean_anomaly_scores=clean_anom_t.numpy(),
        adv_anomaly_scores=adv_anom_t.numpy(),
        clean_rejected=clean_rej_np,
        adv_rejected=adv_rej_np,
        clean_correct=clean_correct_np,
        adv_correct_on_backbone=adv_correct_np,
        target_fpr=0.05,
    )

    # Full adaptive evasion: cleanly correct sample is misclassified AND not rejected by SafetyNet
    evaded_mask = clean_correct_np & (~adv_correct_np) & (~adv_rej_np)
    if np.sum(clean_correct_np) > 0:
        adaptive_evasion_rate = (
            float(np.sum(evaded_mask) / np.sum(clean_correct_np)) * 100.0
        )
    else:
        adaptive_evasion_rate = float(np.mean(evaded_mask)) * 100.0

    metrics["adaptive_evasion_success_rate_pct"] = round(adaptive_evasion_rate, 2)
    metrics["mean_perturbation_norm"] = round(float(mean_norm), 5)
    return metrics, evaded_mask


@torch.no_grad()
def evaluate_cross_node_transferability(
    pipeline: SafetyNetFeaturePipeline,
    source_node_id: int,
    node_svms: Dict[int, PerClassRBFSVM],
    node_thresholds: Optional[Dict[int, torch.Tensor]],
    x_clean: torch.Tensor,
    x_adv_from_source: torch.Tensor,
    y_true: torch.Tensor,
    mean_norm: float,
    k: int = 4,
) -> Dict:
    """
    Evaluates a Type II-Local perturbation batch `x_adv_from_source` (crafted on
    compromised source node `u = source_node_id`) on:
      1. Source node `u` itself (white-box local insider evaluation)
      2. All distinct peer victim nodes `v != u` (cross-node transferability evaluation)

    Computes:
      - `local_whitebox_metrics`: detection & evasion metrics on source node u
      - `mean_peer_victim_metrics`: mean detection & evasion metrics across victim nodes v != u
      - `conditional_cross_node_transfer_rate_pct`: percentage of successful local
        evasions on node u that also bypass victim node v != u
      - `unconditional_cross_node_evasion_rate_pct`: overall adaptive evasion success
        rate across victim nodes v != u
      - `per_victim_transfer_rates_pct`: dict mapping victim_node_id -> conditional transfer %
    """
    src_thresh = node_thresholds.get(source_node_id) if node_thresholds else None
    local_metrics, src_evaded_mask = evaluate_adaptive_attack_on_detector(
        pipeline=pipeline,
        svm=node_svms[source_node_id],
        x_clean=x_clean,
        x_adv=x_adv_from_source,
        y_true=y_true,
        mean_norm=mean_norm,
        k=k,
        quant_thresholds_override=src_thresh,
    )

    victim_metrics_list: List[Dict[str, float]] = []
    cond_transfer_rates: Dict[str, float] = {}
    uncond_evasion_rates: List[float] = []
    num_src_evaded = int(np.sum(src_evaded_mask))

    for vid, v_svm in node_svms.items():
        if vid == source_node_id:
            continue
        v_thresh = node_thresholds.get(vid) if node_thresholds else None
        v_metrics, v_evaded_mask = evaluate_adaptive_attack_on_detector(
            pipeline=pipeline,
            svm=v_svm,
            x_clean=x_clean,
            x_adv=x_adv_from_source,
            y_true=y_true,
            mean_norm=mean_norm,
            k=k,
            quant_thresholds_override=v_thresh,
        )
        victim_metrics_list.append(v_metrics)
        uncond_evasion_rates.append(v_metrics["adaptive_evasion_success_rate_pct"])

        if num_src_evaded > 0:
            cond_rate = (
                float(np.sum(src_evaded_mask & v_evaded_mask) / num_src_evaded) * 100.0
            )
        else:
            cond_rate = v_metrics["adaptive_evasion_success_rate_pct"]
        cond_transfer_rates[f"node_{vid}"] = round(cond_rate, 2)

    agg_victim: Dict[str, float] = {}
    if victim_metrics_list:
        for key in victim_metrics_list[0]:
            agg_victim[key] = round(
                float(np.mean([m[key] for m in victim_metrics_list])),
                4 if key == "auroc" else 2,
            )

    mean_cond_transfer = (
        round(float(np.mean(list(cond_transfer_rates.values()))), 2)
        if cond_transfer_rates
        else 0.0
    )
    std_cond_transfer = (
        round(float(np.std(list(cond_transfer_rates.values()))), 2)
        if cond_transfer_rates
        else 0.0
    )

    return {
        "source_node_id": source_node_id,
        "local_whitebox_metrics": local_metrics,
        "mean_peer_victim_metrics": agg_victim,
        "conditional_cross_node_transfer_rate_pct": mean_cond_transfer,
        "std_conditional_cross_node_transfer_rate_pct": std_cond_transfer,
        "unconditional_cross_node_evasion_rate_pct": round(
            float(np.mean(uncond_evasion_rates)) if uncond_evasion_rates else 0.0, 2
        ),
        "per_victim_conditional_transfer_pct": cond_transfer_rates,
    }