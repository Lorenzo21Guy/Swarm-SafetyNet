#!/usr/bin/env python3
"""
phase5/evaluate_phase5_jitter_and_plots.py — Phase 5 Feature-Squeezing Hardening & Report Compiler
==================================================================================================
Course: CSCI 6960 — Security and Privacy in Machine Learning (Fall 2026)
Author: Lorenzo Carta (cartal@rpi.edu, RCS ID: cartal)

Executes Week 7 (Phase 5) deliverables:
1. Feature-Squeezing Fusion Defense Sweeps Against Cross-Node Type II Transferability:
   - Crafts Type II-Local BPDA perturbations (eps in {8/255, 4/255}, T=80) on compromised
     source peers (N=20 Clique, 8 evaluated peers, 3 sources, alpha=0.1, m_med=5, Q_4).
   - Evaluates 6 victim-side input-space feature-squeezing levels fused with each peer's
     Swarm-SafetyNet RBF-SVM via max(z_SVM(x), z_FS(x)):
       none, bit6, bit5, bit4, med3 (3x3 spatial median), joint (4-bit + 3x3 median).
   - Standardizes both anomaly scores and calibrates the fused threshold strictly on held-out
     clean validation data to match the centralized target FRR.
   - Reports Clean FRR (%), Effective Clean Accuracy (%), Conditional & Unconditional
     Cross-Node Type II-Local Transferability (u -> v), Victim Peer TDR@5%FPR (%),
     Victim Peer AUROC, and Victim End-to-End Robust Accuracy (%).
2. Publication-Ready Plot & Table Compilation (`--mode compile_report_assets`).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

from attacks_type2_bpda import bpda_pgd_attack_single_detector
from datasets import build_dataloaders, set_global_seed
from models import build_backbone
from safetynet_core import SafetyNetFeaturePipeline
from safetynet_svm import PerClassRBFSVM
from threshold_jitter_defense import compile_phase5_figures_and_tables


SQUEEZE_LEVELS: Tuple[str, ...] = ("none", "bit6", "bit5", "bit4", "med3", "joint")


def _log(msg: str) -> None:
    print(msg, flush=True)


# =============================================================================
# 1. Checkpoint Loading & Feature Extraction Helpers (exported for Phase 5)
# =============================================================================

def load_phase1_and_phase4_state(
    phase1_ckpt_path: Path,
    phase4_ckpt_path: Path,
    midpoint_ckpt_path: Path,
    arch: str,
    device: torch.device,
) -> Tuple[
    SafetyNetFeaturePipeline,
    Dict[int, Dict[int, PerClassRBFSVM]],
    List[Dict],
    Optional[float],
]:
    """
    Loads the Phase 1 backbone and Phase 4 Swarm-SafetyNet (N=20, alpha=0.1, m_med=5)
    peer node RBF-SVM detectors (falling back to Midpoint node detectors if Phase 4
    checkpoint is not present).
    """
    if not phase1_ckpt_path.exists():
        raise FileNotFoundError(f"Phase 1 checkpoint not found: {phase1_ckpt_path}")

    ckpt1 = torch.load(phase1_ckpt_path, map_location=device)
    src_ckpt_path = phase4_ckpt_path if phase4_ckpt_path.exists() else midpoint_ckpt_path
    if not src_ckpt_path.exists():
        raise FileNotFoundError(
            f"Neither Phase 4 ({phase4_ckpt_path}) nor Midpoint ({midpoint_ckpt_path}) checkpoint found."
        )
    ckpt_nodes = torch.load(src_ckpt_path, map_location="cpu")

    model, pen_layer, m = build_backbone(arch, num_classes=10)
    model.load_state_dict(ckpt1["model_state_dict"])
    model = model.to(device).eval()

    tau_r = float(ckpt_nodes.get("tau_r", 0.25))
    ckpt_target_frr = ckpt_nodes.get("target_centralized_frr", None)
    if ckpt_target_frr is not None:
        ckpt_target_frr = float(ckpt_target_frr)

    pipeline = SafetyNetFeaturePipeline(
        model=model,
        penultimate_layer=pen_layer,
        penultimate_dim=m,
        tau_r=tau_r,
        quant_levels=(2, 4),
        per_channel=True,
        positive_only=True,
        device=device,
    )

    q_thresh = ckpt_nodes.get("quantizer_thresholds", ckpt1.get("quantizer_thresholds", {}))
    for k, q in pipeline.quantizers.items():
        if k in q_thresh:
            q.thresholds.copy_(q_thresh[k].to(device))
            q.calibrated.fill_(True)
        elif str(k) in q_thresh:
            q.thresholds.copy_(q_thresh[str(k)].to(device))
            q.calibrated.fill_(True)

    raw_nodes = ckpt_nodes.get(
        "reference_n20_alpha01_mmed5_nodes",
        ckpt_nodes.get("reference_n20_alpha01_nodes", []),
    )
    node_svms_by_k: Dict[int, Dict[int, PerClassRBFSVM]] = {2: {}, 4: {}}
    node_meta: List[Dict] = []

    for entry in raw_nodes:
        nid = int(entry["node_id"])
        node_meta.append({"node_id": nid, **entry["part_stats"]})
        svm_states = entry["svm_state_by_k"]
        for k in (2, 4):
            st_k = svm_states[k] if k in svm_states else svm_states[str(k)]
            svm = PerClassRBFSVM(num_classes=10, k=k)
            svm.load_state(st_k)
            node_svms_by_k[k][nid] = svm

    return pipeline, node_svms_by_k, node_meta, ckpt_target_frr


def split_val_and_test_from_loader(
    test_loader: DataLoader,
    val_samples: int = 1200,
    eval_samples: int = 256,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    imgs_list, tgts_list = [], []
    total_needed = val_samples + eval_samples
    seen = 0
    for images, targets in test_loader:
        imgs_list.append(images)
        tgts_list.append(targets)
        seen += int(targets.size(0))
        if seen >= total_needed:
            break

    all_x = torch.cat(imgs_list, dim=0)[:total_needed]
    all_y = torch.cat(tgts_list, dim=0)[:total_needed]
    x_eval = all_x[:eval_samples]
    y_eval = all_y[:eval_samples]
    x_val = all_x[eval_samples : eval_samples + val_samples]
    y_val = all_y[eval_samples : eval_samples + val_samples]
    return x_val, y_val, x_eval, y_eval


@torch.no_grad()
def extract_raw_phi_preds_ratios(
    pipeline: SafetyNetFeaturePipeline,
    x_tensor: torch.Tensor,
    batch_size: int = 128,
) -> Dict[str, torch.Tensor]:
    device = pipeline.device
    phi_l, preds_l, ratios_l = [], [], []
    for i in range(0, x_tensor.size(0), batch_size):
        b = x_tensor[i : i + batch_size].to(device)
        out = pipeline.forward_inspect(b)
        phi_l.append(out["phi"].cpu())
        preds_l.append(out["pred_class"].cpu())
        ratios_l.append(out["ratio"].cpu())
    return {
        "phi": torch.cat(phi_l, dim=0),
        "preds": torch.cat(preds_l, dim=0),
        "ratios": torch.cat(ratios_l, dim=0),
    }


# =============================================================================
# 2. Feature Squeezing Transforms & Fused Anomaly Scoring
# =============================================================================

@torch.no_grad()
def forward_probs(
    model: nn.Module,
    x: torch.Tensor,
    device: torch.device,
    batch_size: int = 128,
) -> torch.Tensor:
    probs_l = []
    for i in range(0, x.size(0), batch_size):
        b = x[i : i + batch_size].to(device)
        probs_l.append(F.softmax(model(b), dim=1).cpu())
    return torch.cat(probs_l, dim=0)


def bit_depth_squeeze(x: torch.Tensor, x_min: float, x_max: float, bits: int) -> torch.Tensor:
    """Quantizes normalized tensor values to `bits` discrete levels across [x_min, x_max]."""
    levels = float((1 << bits) - 1)
    span = max(x_max - x_min, 1e-6)
    scaled = ((x - x_min) / span).clamp(0.0, 1.0)
    q = torch.round(scaled * levels) / levels
    return q * span + x_min


def median_filter_3x3(x: torch.Tensor) -> torch.Tensor:
    """Fast 3x3 spatial median filter in pure PyTorch."""
    b, c, h, w = x.shape
    x_pad = F.pad(x, (1, 1, 1, 1), mode="reflect")
    patches = x_pad.unfold(2, 3, 1).unfold(3, 3, 1)  # (B, C, H, W, 3, 3)
    patches = patches.contiguous().view(b, c, h, w, 9)
    return patches.median(dim=-1).values


def compute_all_fs_discrepancies(
    model: nn.Module,
    x: torch.Tensor,
    x_min: float,
    x_max: float,
    device: torch.device,
    batch_size: int = 128,
) -> Dict[str, np.ndarray]:
    """
    Computes L1 softmax discrepancy D_FS(x) = max_{s in S} ||p(x) - p(s(x))||_1
    for all 6 squeeze levels in a single pass.
    """
    p_raw = forward_probs(model, x, device, batch_size=batch_size)
    p_bit6 = forward_probs(model, bit_depth_squeeze(x, x_min, x_max, bits=6), device, batch_size=batch_size)
    p_bit5 = forward_probs(model, bit_depth_squeeze(x, x_min, x_max, bits=5), device, batch_size=batch_size)
    p_bit4 = forward_probs(model, bit_depth_squeeze(x, x_min, x_max, bits=4), device, batch_size=batch_size)
    p_med3 = forward_probs(model, median_filter_3x3(x), device, batch_size=batch_size)

    d_bit6 = (p_raw - p_bit6).abs().sum(dim=1).numpy().astype(np.float64)
    d_bit5 = (p_raw - p_bit5).abs().sum(dim=1).numpy().astype(np.float64)
    d_bit4 = (p_raw - p_bit4).abs().sum(dim=1).numpy().astype(np.float64)
    d_med3 = (p_raw - p_med3).abs().sum(dim=1).numpy().astype(np.float64)

    return {
        "none": np.zeros(x.size(0), dtype=np.float64),
        "bit6": d_bit6,
        "bit5": d_bit5,
        "bit4": d_bit4,
        "med3": d_med3,
        "joint": np.maximum(d_bit4, d_med3),
    }


def score_svm_anomaly(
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


def calibrate_fused_detector(
    svm_val: np.ndarray,
    fs_val: np.ndarray,
    squeeze_level: str,
    target_frr: float,
) -> Dict[str, float]:
    """
    Standardizes SVM anomaly margin and D_FS(x) on clean validation data,
    combines them via max(z_SVM, z_FS), and calibrates threshold tau to match target_frr.
    """
    mu_svm = float(np.mean(svm_val))
    sd_svm = float(max(np.std(svm_val), 1e-6))
    z_svm_val = (svm_val - mu_svm) / sd_svm

    if squeeze_level == "none":
        mu_fs, sd_fs = 0.0, 1.0
        fused_val = z_svm_val
    else:
        mu_fs = float(np.mean(fs_val))
        sd_fs = float(max(np.std(fs_val), 1e-6))
        z_fs_val = (fs_val - mu_fs) / sd_fs
        fused_val = np.maximum(z_svm_val, z_fs_val)

    q = float(np.clip(1.0 - target_frr, 0.5, 0.999))
    tau = float(np.quantile(fused_val, q))
    return {
        "mu_svm": mu_svm,
        "sd_svm": sd_svm,
        "mu_fs": mu_fs,
        "sd_fs": sd_fs,
        "tau": tau,
    }


def apply_fused_detector(
    svm_scores: np.ndarray,
    fs_scores: np.ndarray,
    squeeze_level: str,
    calib: Dict[str, float],
) -> np.ndarray:
    z_svm = (svm_scores - calib["mu_svm"]) / calib["sd_svm"]
    if squeeze_level == "none":
        return z_svm
    z_fs = (fs_scores - calib["mu_fs"]) / calib["sd_fs"]
    return np.maximum(z_svm, z_fs)


def evaluate_victim_metrics(
    clean_scores: np.ndarray,
    adv_scores: np.ndarray,
    tau: float,
    clean_correct_mask: np.ndarray,
    adv_fooled_clf_mask: np.ndarray,
    source_evaded_mask: np.ndarray,
) -> Dict[str, float]:
    """Evaluates a single victim peer against clean and source-crafted BPDA inputs."""
    clean_corr_scores = clean_scores[clean_correct_mask]
    clean_frr = float(np.mean(clean_corr_scores > tau)) if clean_corr_scores.size else 0.0
    clean_acc = float(np.mean(clean_correct_mask))
    eff_clean_acc = clean_acc * (1.0 - clean_frr)

    adv_accepted = adv_scores <= tau
    uncond_evasion = float(np.mean(adv_fooled_clf_mask & adv_accepted))
    e2e_rob = 1.0 - uncond_evasion

    src_idx = np.where(source_evaded_mask)[0]
    if src_idx.size > 0:
        adv_sub_scores = adv_scores[src_idx]
        cond_transfer = float(np.mean(adv_fooled_clf_mask[src_idx] & (adv_sub_scores <= tau)))
    else:
        adv_sub_scores = adv_scores
        cond_transfer = 0.0

    if clean_corr_scores.size > 0 and adv_sub_scores.size > 0:
        y_bin = np.concatenate([np.zeros(clean_corr_scores.size), np.ones(adv_sub_scores.size)])
        s_all = np.concatenate([clean_corr_scores, adv_sub_scores])
        try:
            auroc = float(roc_auc_score(y_bin, s_all))
        except ValueError:
            auroc = 0.5
        tau_5 = float(np.quantile(clean_corr_scores, 0.95))
        tdr_5 = float(np.mean(adv_sub_scores > tau_5))
    else:
        auroc = 0.5
        tdr_5 = 0.0

    return {
        "clean_frr_pct": clean_frr * 100.0,
        "effective_clean_accuracy_pct": eff_clean_acc * 100.0,
        "conditional_transfer_pct": cond_transfer * 100.0,
        "unconditional_evasion_pct": uncond_evasion * 100.0,
        "tdr_at_5pct_fpr_pct": tdr_5 * 100.0,
        "auroc": auroc,
        "e2e_robust_accuracy_pct": e2e_rob * 100.0,
    }


# =============================================================================
# 3. Main Phase 5 Feature-Squeezing Evaluation
# =============================================================================

def run_phase5_evaluation(
    dataset: str,
    arch: str,
    data_dir: str = "./data",
    phase1_dir: str = "./checkpoints/phase1",
    phase4_dir: str = "./checkpoints/phase4",
    midpoint_dir: str = "./checkpoints/midpoint",
    output_dir: str = "./checkpoints/phase5",
    target_frr: Optional[float] = None,
    pgd_steps: int = 80,
    max_eval_samples: int = 256,
    num_source_nodes: int = 3,
    seed: int = 42,
) -> Dict:
    """
    Executes the Phase 5 Feature-Squeezing Fusion evaluation across
    squeeze_level in {none, bit6, bit5, bit4, med3, joint} for eps in {8/255, 4/255}.
    """
    set_global_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tag = f"{arch.lower()}_{dataset.lower()}"

    p1_ckpt = Path(phase1_dir) / f"{tag}_phase1.pt"
    p4_ckpt = Path(phase4_dir) / f"{tag}_phase4_gossip.pt"
    mp_ckpt = Path(midpoint_dir) / f"{tag}_midpoint_swarm.pt"
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    _log(f"[Phase 5] Loading Phase 1 & Phase 4 Swarm-SafetyNet checkpoints for {tag} on {device}...")
    start_t = time.time()
    pipeline, base_svms_by_k, _, ckpt_target_frr = load_phase1_and_phase4_state(
        p1_ckpt, p4_ckpt, mp_ckpt, arch=arch, device=device
    )

    if target_frr is not None:
        base_target_frr = float(target_frr)
    elif ckpt_target_frr is not None:
        base_target_frr = float(ckpt_target_frr)
    else:
        base_target_frr = 0.0722 if dataset.lower() == "cifar10" else 0.0650

    _log(f"[Phase 5] Building dataloaders for {dataset} (num_workers=0 for stability)...")
    _, _, test_loader = build_dataloaders(
        dataset=dataset, data_dir=data_dir, batch_size=128, num_workers=0, download=True
    )
    x_val, y_val, x_eval, y_eval = split_val_and_test_from_loader(
        test_loader, val_samples=1200, eval_samples=max_eval_samples
    )

    _log(f"[Phase 5] Extracting validation ({x_val.size(0)}) and eval ({x_eval.size(0)}) features...")
    val_raw = extract_raw_phi_preds_ratios(pipeline, x_val, batch_size=128)
    val_corr_mask = val_raw["preds"].eq(y_val)
    x_val_corr = x_val[val_corr_mask]
    val_phi_corr = val_raw["phi"][val_corr_mask]
    val_preds_corr = val_raw["preds"][val_corr_mask]
    val_ratios_corr = val_raw["ratios"][val_corr_mask]

    eval_raw = extract_raw_phi_preds_ratios(pipeline, x_eval, batch_size=128)
    clean_correct_mask = eval_raw["preds"].eq(y_eval).numpy()

    x_min = float(x_val_corr.min().item())
    x_max = float(x_val_corr.max().item())

    # Precompute clean Feature-Squeezing discrepancies once for val and eval
    fs_val_by_level = compute_all_fs_discrepancies(
        pipeline.model, x_val_corr, x_min, x_max, device
    )
    fs_clean_eval_by_level = compute_all_fs_discrepancies(
        pipeline.model, x_eval, x_min, x_max, device
    )

    all_node_ids = sorted(base_svms_by_k[4].keys())
    num_nodes = len(all_node_ids)
    source_nodes = all_node_ids[: min(num_source_nodes, num_nodes)]
    base_thresh_q4 = pipeline.quantizers[4].thresholds.detach().cpu().clone()
    pgd_batch_size = 64 if arch.lower().startswith("vgg") else 128

    # Precompute clean SVM scores & calibrated fused thresholds for every peer and squeeze level
    svm_val_by_node: Dict[int, np.ndarray] = {}
    svm_clean_eval_by_node: Dict[int, np.ndarray] = {}
    calib_by_node_level: Dict[int, Dict[str, Dict[str, float]]] = {}
    fused_clean_by_node_level: Dict[int, Dict[str, np.ndarray]] = {}

    for nid in all_node_ids:
        svm_n = base_svms_by_k[4][nid]
        s_val, _ = score_svm_anomaly(
            svm_n, val_phi_corr, val_preds_corr, val_ratios_corr, base_thresh_q4
        )
        s_eval, _ = score_svm_anomaly(
            svm_n, eval_raw["phi"], eval_raw["preds"], eval_raw["ratios"], base_thresh_q4
        )
        svm_val_by_node[nid] = s_val
        svm_clean_eval_by_node[nid] = s_eval
        calib_by_node_level[nid] = {}
        fused_clean_by_node_level[nid] = {}
        for lvl in SQUEEZE_LEVELS:
            cal = calibrate_fused_detector(s_val, fs_val_by_level[lvl], lvl, base_target_frr)
            calib_by_node_level[nid][lvl] = cal
            fused_clean_by_node_level[nid][lvl] = apply_fused_detector(
                s_eval, fs_clean_eval_by_level[lvl], lvl, cal
            )

    # Craft BPDA attacks once per (eps, source_node) and evaluate all 6 squeeze levels
    sweeps_by_eps: Dict[int, Dict[str, Dict]] = {8: {}, 4: {}}

    for eps_int in (8, 4):
        eps_val = float(eps_int) / 255.0
        _log(
            f"[Phase 5] Crafting Type II-Local BPDA attacks (eps={eps_int}/255, "
            f"T={pgd_steps}, {len(source_nodes)} sources, {num_nodes} peers)..."
        )

        crafted_sources = []
        for sid in source_nodes:
            t_src = time.time()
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
            _, src_accepted = score_svm_anomaly(
                src_svm, adv_raw["phi"], adv_raw["preds"], adv_raw["ratios"], base_thresh_q4
            )
            fooled_clf = adv_raw["preds"].ne(y_eval).numpy()
            src_evaded = fooled_clf & src_accepted
            fs_adv_by_level = compute_all_fs_discrepancies(
                pipeline.model, x_adv, x_min, x_max, device
            )
            # Precompute victim SVM scores for all v != sid
            victim_svm_scores = {
                vid: score_svm_anomaly(
                    base_svms_by_k[4][vid],
                    adv_raw["phi"],
                    adv_raw["preds"],
                    adv_raw["ratios"],
                    base_thresh_q4,
                )[0]
                for vid in all_node_ids
                if vid != sid
            }
            _log(
                f"  -> eps={eps_int}/255 Source {sid}: crafted in {time.time() - t_src:.1f}s | "
                f"source evasion = {src_evaded.mean() * 100.0:.2f}%"
            )
            crafted_sources.append({
                "sid": sid,
                "fooled_clf": fooled_clf,
                "src_evaded": src_evaded,
                "fs_adv_by_level": fs_adv_by_level,
                "victim_svm_scores": victim_svm_scores,
            })

        # Evaluate each squeeze level across all (source, victim != source) pairs
        for lvl in SQUEEZE_LEVELS:
            src_frrs, src_effs, src_conds, src_unconds = [], [], [], []
            src_tdrs, src_aurocs, src_e2es = [], [], []

            for item in crafted_sources:
                sid = item["sid"]
                victim_ids = [vid for vid in all_node_ids if vid != sid]
                per_victim = []
                for vid in victim_ids:
                    cal = calib_by_node_level[vid][lvl]
                    fused_adv = apply_fused_detector(
                        item["victim_svm_scores"][vid],
                        item["fs_adv_by_level"][lvl],
                        lvl,
                        cal,
                    )
                    m = evaluate_victim_metrics(
                        clean_scores=fused_clean_by_node_level[vid][lvl],
                        adv_scores=fused_adv,
                        tau=cal["tau"],
                        clean_correct_mask=clean_correct_mask,
                        adv_fooled_clf_mask=item["fooled_clf"],
                        source_evaded_mask=item["src_evaded"],
                    )
                    per_victim.append(m)

                src_frrs.append(float(np.mean([v["clean_frr_pct"] for v in per_victim])))
                src_effs.append(float(np.mean([v["effective_clean_accuracy_pct"] for v in per_victim])))
                src_conds.append(float(np.mean([v["conditional_transfer_pct"] for v in per_victim])))
                src_unconds.append(float(np.mean([v["unconditional_evasion_pct"] for v in per_victim])))
                src_tdrs.append(float(np.mean([v["tdr_at_5pct_fpr_pct"] for v in per_victim])))
                src_aurocs.append(float(np.mean([v["auroc"] for v in per_victim])))
                src_e2es.append(float(np.mean([v["e2e_robust_accuracy_pct"] for v in per_victim])))

            entry = {
                "squeeze_level": lvl,
                "mean_victim_clean_frr_pct": round(float(np.mean(src_frrs)), 2),
                "mean_victim_effective_clean_accuracy_pct": round(float(np.mean(src_effs)), 2),
                "mean_conditional_cross_node_transfer_rate_pct": round(float(np.mean(src_conds)), 2),
                "std_conditional_cross_node_transfer_rate_pct": round(float(np.std(src_conds)), 2),
                "mean_unconditional_cross_node_evasion_rate_pct": round(float(np.mean(src_unconds)), 2),
                "mean_victim_peer_tdr_at_5pct_fpr_pct": round(float(np.mean(src_tdrs)), 2),
                "mean_victim_peer_auroc": round(float(np.mean(src_aurocs)), 4),
                "mean_victim_peer_e2e_robust_accuracy_pct": round(float(np.mean(src_e2es)), 2),
            }
            sweeps_by_eps[eps_int][lvl] = entry
            _log(
                f"  [eps={eps_int}/255 | {lvl:<5}] "
                f"FRR={entry['mean_victim_clean_frr_pct']:.2f}% | "
                f"EffAcc={entry['mean_victim_effective_clean_accuracy_pct']:.2f}% | "
                f"Transfer={entry['mean_conditional_cross_node_transfer_rate_pct']:.2f}% | "
                f"TDR@5%={entry['mean_victim_peer_tdr_at_5pct_fpr_pct']:.2f}% | "
                f"AUROC={entry['mean_victim_peer_auroc']:.4f} | "
                f"E2E={entry['mean_victim_peer_e2e_robust_accuracy_pct']:.2f}%"
            )

    elapsed_min = (time.time() - start_t) / 60.0

    summary = {
        "tag": tag,
        "arch": arch,
        "dataset": dataset,
        "defense_family": "feature_squeezing_fusion",
        "num_evaluated_nodes": num_nodes,
        "num_source_nodes": len(source_nodes),
        "target_frr_pct": round(base_target_frr * 100.0, 2),
        "pgd_steps_T": pgd_steps,
        "eval_samples": int(x_eval.size(0)),
        "runtime_minutes": round(elapsed_min, 2),
        "feature_squeezing_sweep_Q4_eps8": sweeps_by_eps[8],
        "feature_squeezing_sweep_Q4_eps4": sweeps_by_eps[4],
    }

    ckpt_out = out_dir / f"{tag}_phase5_feature_squeezing.pt"
    torch.save(summary, ckpt_out)
    json_out = out_dir / f"{tag}_phase5_metrics.json"
    with open(json_out, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    pipeline.close()
    _log(f"[Phase 5] Saved checkpoint to {ckpt_out} and metrics to {json_out} ({elapsed_min:.2f} min).")
    return summary


def run_phase5_selftest() -> Dict:
    """Deterministic Phase 5 self-test verifying feature squeezing transforms and fusion calibration."""
    set_global_seed(42)
    x = torch.randn(4, 3, 32, 32)
    x_min, x_max = float(x.min().item()), float(x.max().item())

    for bits in (6, 5, 4):
        xq = bit_depth_squeeze(x, x_min, x_max, bits=bits)
        assert xq.shape == x.shape
        assert float(xq.min().item()) >= x_min - 1e-5
        assert float(xq.max().item()) <= x_max + 1e-5

    const_img = torch.full((2, 3, 32, 32), 0.75)
    xm = median_filter_3x3(const_img)
    assert xm.shape == const_img.shape
    assert torch.allclose(xm, const_img)

    rng = np.random.default_rng(42)
    cal = calibrate_fused_detector(rng.normal(size=500), rng.uniform(size=500), "med3", 0.0722)
    assert np.isfinite(cal["tau"]) and cal["sd_svm"] > 0.0 and cal["sd_fs"] > 0.0

    res = {
        "squeeze_levels_verified": list(SQUEEZE_LEVELS),
        "fusion_calibration_tau": round(cal["tau"], 4),
    }
    _log("[Phase 5 Self-Test] All assertions passed successfully:")
    _log(json.dumps(res, indent=2))
    return res


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Swarm-SafetyNet Phase 5: Feature-Squeezing Hardening & Report Plot/Table Compiler"
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="evaluate",
        choices=["evaluate", "compile_report_assets", "selftest"],
        help="'evaluate' runs feature-squeezing sweeps; 'compile_report_assets' builds plots/tables; 'selftest' runs unit checks.",
    )
    parser.add_argument("--dataset", type=str, default="cifar10", choices=["cifar10", "svhn"])
    parser.add_argument("--arch", type=str, default="resnet20", choices=["resnet20", "vgg16_bn"])
    parser.add_argument("--data-dir", type=str, default="./data")
    parser.add_argument("--phase1-dir", type=str, default="./checkpoints/phase1")
    parser.add_argument("--phase4-dir", type=str, default="./checkpoints/phase4")
    parser.add_argument("--midpoint-dir", type=str, default="./checkpoints/midpoint")
    parser.add_argument("--output-dir", type=str, default="./checkpoints/phase5")
    parser.add_argument("--target-frr", type=float, default=None)
    parser.add_argument("--pgd-steps", type=int, default=80)
    parser.add_argument("--max-eval-samples", type=int, default=256)
    parser.add_argument("--num-source-nodes", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.mode == "selftest":
        run_phase5_selftest()
        return
    if args.mode == "compile_report_assets":
        out = compile_phase5_figures_and_tables(
            checkpoints_root=Path(args.output_dir).parent,
            output_dir=Path(args.output_dir),
        )
        _log("[Phase 5 Report Compiler] Generated figures and LaTeX/CSV tables:")
        _log(json.dumps(out, indent=2))
        return

    run_phase5_evaluation(
        dataset=args.dataset,
        arch=args.arch,
        data_dir=args.data_dir,
        phase1_dir=args.phase1_dir,
        phase4_dir=args.phase4_dir,
        midpoint_dir=args.midpoint_dir,
        output_dir=args.output_dir,
        target_frr=args.target_frr,
        pgd_steps=args.pgd_steps,
        max_eval_samples=args.max_eval_samples,
        num_source_nodes=args.num_source_nodes,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()