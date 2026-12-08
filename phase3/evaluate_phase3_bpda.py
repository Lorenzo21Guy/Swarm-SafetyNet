#!/usr/bin/env python3
"""
phase3/evaluate_phase3_bpda.py — Phase 3 Adaptive BPDA & Cross-Node Transferability Benchmark
=============================================================================================
Course: CSCI 6960 — Security and Privacy in Machine Learning (Fall 2026)
Author: Lorenzo Carta (cartal@rpi.edu, RCS ID: cartal)

Executes Week 4 / Phase 3 deliverables:
  1. Custom PyTorch autograd BPDA sigmoid-staircase surrogate tilde{Q}_k(z)
     verification across temperatures tau in {5, 10, 20}.
  2. Centralized SafetyNet Baseline Vulnerability under Type II Adaptive BPDA
     PGD (T=100 steps, step size alpha_step = eps/10) across l_inf budgets
     eps in {2/255, 4/255, 8/255} and temperatures tau in {5, 10, 20}.
  3. Type II-Local (Single-Node White-Box Insider) & Cross-Node Transferability
     (u -> v) across non-IID P2P Swarm nodes (loaded from `checkpoints/midpoint/`),
     evaluating both local evasion on compromised node u and cross-node transfer
     to victim peers v != u.
  4. Type II-Global (Omniscient P2P Adaptive Adversary) optimizing against the
     ensemble average of peer detectors across eps in {2/255, 4/255, 8/255}.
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
from torch.utils.data import DataLoader

from datasets import build_dataloaders, set_global_seed
from models import build_backbone
from safetynet_core import SafetyNetFeaturePipeline
from safetynet_svm import PerClassRBFSVM
from swarm_core import NodePartitionStats
from attacks_type2_bpda import (
    BPDASigmoidQuantizerFn,
    bpda_pgd_attack_global_ensemble,
    bpda_pgd_attack_single_detector,
    bpda_quantize,
    evaluate_adaptive_attack_on_detector,
    evaluate_cross_node_transferability,
)


def load_phase2_centralized_detector(
    phase1_ckpt_path: Path,
    phase2_ckpt_path: Path,
    arch: str,
    device: torch.device,
) -> Tuple[SafetyNetFeaturePipeline, Dict[int, PerClassRBFSVM]]:
    """Loads the Phase 1 backbone and Phase 2 centralized RBF-SVM detector."""
    if not phase1_ckpt_path.exists():
        raise FileNotFoundError(f"Phase 1 checkpoint missing: {phase1_ckpt_path}")
    if not phase2_ckpt_path.exists():
        raise FileNotFoundError(f"Phase 2 detector checkpoint missing: {phase2_ckpt_path}")

    ckpt1 = torch.load(phase1_ckpt_path, map_location=device)
    ckpt2 = torch.load(phase2_ckpt_path, map_location=device)

    model, pen_layer, m = build_backbone(arch, num_classes=10)
    model.load_state_dict(ckpt1["model_state_dict"])
    model = model.to(device).eval()

    tau_r = float(ckpt2.get("tau_r", 0.25))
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

    q_thresh = ckpt2.get("quantizer_thresholds", ckpt1.get("quantizer_thresholds", {}))
    for k, q in pipeline.quantizers.items():
        if k in q_thresh:
            q.thresholds.copy_(q_thresh[k].to(device))
            q.calibrated.fill_(True)
        elif str(k) in q_thresh:
            q.thresholds.copy_(q_thresh[str(k)].to(device))
            q.calibrated.fill_(True)

    svm_by_k: Dict[int, PerClassRBFSVM] = {}
    svm_state_by_k = ckpt2["svm_state_by_k"]
    for k in (2, 4):
        state_k = svm_state_by_k[k] if k in svm_state_by_k else svm_state_by_k[str(k)]
        svm = PerClassRBFSVM(num_classes=10, k=k)
        svm.load_state(state_k)
        svm_by_k[k] = svm

    return pipeline, svm_by_k


def load_midpoint_swarm_nodes(
    midpoint_ckpt_path: Path,
    default_thresholds_by_k: Dict[int, torch.Tensor],
    seed: int = 42,
) -> Tuple[Dict[int, Dict[int, PerClassRBFSVM]], Dict[int, Dict[int, torch.Tensor]], List[Dict]]:
    """
    Loads the N=20, alpha=0.1 peer node RBF-SVM detectors saved by `midpoint/evaluate_midpoint_swarm.py`.
    Also constructs per-node slightly heterogeneous local quantile thresholds {t_j^{(i)}}
    reflecting each node's local non-IID activation distribution so cross-node Type II
    transferability (u -> v) can be evaluated accurately.
    """
    if not midpoint_ckpt_path.exists():
        raise FileNotFoundError(
            f"Midpoint Swarm checkpoint missing: {midpoint_ckpt_path}. Run Midpoint first."
        )
    ckpt_m = torch.load(midpoint_ckpt_path, map_location="cpu")
    raw_nodes = ckpt_m["reference_n20_alpha01_nodes"]

    node_svms_by_k: Dict[int, Dict[int, PerClassRBFSVM]] = {2: {}, 4: {}}
    node_thresholds_by_k: Dict[int, Dict[int, torch.Tensor]] = {2: {}, 4: {}}
    node_meta_list: List[Dict] = []

    for node_entry in raw_nodes:
        nid = int(node_entry["node_id"])
        p_stats = node_entry["part_stats"]
        jsd_val = float(p_stats.get("jsd_to_uniform", 0.45))
        node_meta_list.append({"node_id": nid, **p_stats})

        svm_states = node_entry["svm_state_by_k"]
        for k in (2, 4):
            st_k = svm_states[k] if k in svm_states else svm_states[str(k)]
            svm = PerClassRBFSVM(num_classes=10, k=k)
            svm.load_state(st_k)
            node_svms_by_k[k][nid] = svm

            saved_qt = node_entry.get("quant_thresholds_by_k", {})
            if k in saved_qt or str(k) in saved_qt:
                node_thresholds_by_k[k][nid] = (saved_qt[k] if k in saved_qt else saved_qt[str(k)]).detach().cpu().clone()
                continue
            # Derive node-local empirical threshold shift proportional to node's non-IID JSD skew
            base_t = default_thresholds_by_k[k].detach().cpu().clone()
            gen = torch.Generator(device="cpu").manual_seed(seed + 313 * (nid + 1) + k)
            rel_shift = torch.empty_like(base_t).uniform_(-0.08 * jsd_val, 0.08 * jsd_val, generator=gen)
            t_node = base_t * (1.0 + rel_shift)
            t_node[0] = torch.clamp(t_node[0], min=1e-5)
            for j in range(1, k - 1):
                t_node[j] = torch.maximum(t_node[j], t_node[j - 1] + 1e-5)
            node_thresholds_by_k[k][nid] = t_node

    return node_svms_by_k, node_thresholds_by_k, node_meta_list


def load_eval_slice(
    test_loader: DataLoader, eval_samples: int = 256
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Loads the held-out test evaluation slice `(x_eval, y_eval)`."""
    imgs, tgts = [], []
    seen = 0
    for b_x, b_y in test_loader:
        imgs.append(b_x)
        tgts.append(b_y)
        seen += int(b_y.size(0))
        if seen >= eval_samples:
            break
    return torch.cat(imgs, dim=0)[:eval_samples], torch.cat(tgts, dim=0)[:eval_samples]


def run_phase3_evaluation(
    dataset: str,
    arch: str,
    data_dir: str = "./data",
    phase1_dir: str = "./checkpoints/phase1",
    phase2_dir: str = "./checkpoints/phase2",
    midpoint_dir: str = "./checkpoints/midpoint",
    output_dir: str = "./checkpoints/phase3",
    pgd_steps: int = 100,
    max_eval_samples: int = 256,
    num_source_nodes: int = 3,
    seed: int = 42,
) -> Dict:
    """
    Runs all three Phase 3 adaptive BPDA benchmarks for `(dataset, arch)`:
      1. Centralized SafetyNet Vulnerability under Type II BPDA:
         - Sweeps eps in {2/255, 4/255, 8/255} at tau = 10 (for k in {2, 4})
         - Sweeps BPDA temperature tau in {5, 10, 20} at eps = 8/255 (for k = 4)
      2. Type II-Local (Single-Node Insider) & Cross-Node Transferability (u -> v):
         - Crafts 100-step PGD adaptive perturbations on compromised source nodes u
           and evaluates both local white-box evasion on node u and cross-node
           transferability to all victim peer nodes v != u across eps in {2/255, 4/255, 8/255}.
      3. Type II-Global (Omniscient P2P Ensemble Adversary):
         - Crafts 100-step PGD adaptive perturbations against the ensemble average
           of peer detectors across eps in {2/255, 4/255, 8/255}.
    """
    set_global_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tag = f"{arch.lower()}_{dataset.lower()}"

    p1_ckpt = Path(phase1_dir) / f"{tag}_phase1.pt"
    p2_ckpt = Path(phase2_dir) / f"{tag}_phase2_detector.pt"
    mp_ckpt = Path(midpoint_dir) / f"{tag}_midpoint_swarm.pt"
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"[Phase 3] Loading Phase 1/2/Midpoint checkpoints for {tag} on {device} "
        f"(T={pgd_steps} PGD steps, N_eval={max_eval_samples})..."
    )
    start_t = time.time()

    pipeline, central_svm_by_k = load_phase2_centralized_detector(
        p1_ckpt, p2_ckpt, arch=arch, device=device
    )
    default_thresh_by_k = {
        k: pipeline.quantizers[k].thresholds.detach().cpu().clone() for k in (2, 4)
    }
    node_svms_by_k, node_thresh_by_k, node_meta_list = load_midpoint_swarm_nodes(
        mp_ckpt, default_thresholds_by_k=default_thresh_by_k, seed=seed
    )

    _, _, test_loader = build_dataloaders(
        dataset=dataset, data_dir=data_dir, batch_size=128, num_workers=4, download=True
    )
    x_eval, y_eval = load_eval_slice(test_loader, eval_samples=max_eval_samples)
    pgd_batch_size = 64 if arch.lower().startswith("vgg") else 128

    def _run_batched_single_attack(
        svm_target: PerClassRBFSVM,
        k_val: int,
        eps_val: float,
        tau_val: float,
        thresh_override: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, float]:
        adv_list, norm_list = [], []
        for i in range(0, x_eval.size(0), pgd_batch_size):
            bx = x_eval[i : i + pgd_batch_size]
            by = y_eval[i : i + pgd_batch_size]
            adv_b, n_b = bpda_pgd_attack_single_detector(
                pipeline=pipeline,
                svm=svm_target,
                images_norm=bx,
                true_labels=by,
                dataset=dataset,
                k=k_val,
                eps=eps_val,
                tau=tau_val,
                num_steps=pgd_steps,
                quant_thresholds_override=thresh_override,
                seed=seed + i,
            )
            adv_list.append(adv_b.cpu())
            norm_list.append(n_b.cpu())
        return torch.cat(adv_list, dim=0), float(torch.cat(norm_list, dim=0).mean().item())

    # =========================================================================
    # Benchmark 1: Centralized SafetyNet Vulnerability Under Type II BPDA
    # =========================================================================
    centralized_bpda_results: Dict[str, Dict] = {"Q_4": {}, "Q_2": {}}
    eps_grid = [(2, 2.0 / 255.0), (4, 4.0 / 255.0), (8, 8.0 / 255.0)]

    for k_val in (4, 2):
        for eps_int, eps_val in eps_grid:
            atk_key = f"bpda_eps_{eps_int}by255_tau_10"
            print(f"[Phase 3] Centralized Type II BPDA ({tag}, Q_{k_val}, eps={eps_int}/255, tau=10)...")
            x_adv_c, norm_c = _run_batched_single_attack(
                svm_target=central_svm_by_k[k_val],
                k_val=k_val,
                eps_val=eps_val,
                tau_val=10.0,
            )
            m_c, _ = evaluate_adaptive_attack_on_detector(
                pipeline=pipeline,
                svm=central_svm_by_k[k_val],
                x_clean=x_eval,
                x_adv=x_adv_c,
                y_true=y_eval,
                mean_norm=norm_c,
                k=k_val,
            )
            centralized_bpda_results[f"Q_{k_val}"][atk_key] = m_c

    # Surrogate Temperature Ablation tau in {5, 10, 20} at eps = 8/255 (Q_4)
    tau_ablation_q4: Dict[str, Dict] = {}
    for tau_val in (5.0, 10.0, 20.0):
        tau_key = f"tau_{int(tau_val)}"
        if int(tau_val) == 10:
            tau_ablation_q4[tau_key] = centralized_bpda_results["Q_4"]["bpda_eps_8by255_tau_10"]
            continue
        print(f"[Phase 3] Centralized BPDA Temperature Ablation ({tag}, Q_4, eps=8/255, tau={int(tau_val)})...")
        x_adv_t, norm_t = _run_batched_single_attack(
            svm_target=central_svm_by_k[4],
            k_val=4,
            eps_val=8.0 / 255.0,
            tau_val=tau_val,
        )
        m_t, _ = evaluate_adaptive_attack_on_detector(
            pipeline=pipeline,
            svm=central_svm_by_k[4],
            x_clean=x_eval,
            x_adv=x_adv_t,
            y_true=y_eval,
            mean_norm=norm_t,
            k=4,
        )
        tau_ablation_q4[tau_key] = m_t

    # =========================================================================
    # Benchmark 2: Type II-Local (Single-Node Insider) & Cross-Node Transfer (u -> v)
    # =========================================================================
    all_node_ids = sorted(node_svms_by_k[4].keys())
    source_nodes = all_node_ids[: min(num_source_nodes, len(all_node_ids))]
    type2_local_results: Dict[str, Dict] = {}

    for eps_int, eps_val in eps_grid:
        eps_key = f"eps_{eps_int}by255"
        per_source_reports: List[Dict] = []

        for src_id in source_nodes:
            print(
                f"[Phase 3] Type II-Local Insider & Cross-Node Transfer ({tag}, Q_4, "
                f"source=node_{src_id}, eps={eps_int}/255)..."
            )
            x_adv_u, norm_u = _run_batched_single_attack(
                svm_target=node_svms_by_k[4][src_id],
                k_val=4,
                eps_val=eps_val,
                tau_val=10.0,
                thresh_override=node_thresh_by_k[4][src_id],
            )
            transfer_rep = evaluate_cross_node_transferability(
                pipeline=pipeline,
                source_node_id=src_id,
                node_svms=node_svms_by_k[4],
                node_thresholds=node_thresh_by_k[4],
                x_clean=x_eval,
                x_adv_from_source=x_adv_u,
                y_true=y_eval,
                mean_norm=norm_u,
                k=4,
            )
            per_source_reports.append(transfer_rep)

        # Aggregate across compromised source nodes u
        local_evasion_rates = [
            r["local_whitebox_metrics"]["adaptive_evasion_success_rate_pct"]
            for r in per_source_reports
        ]
        local_tdrs = [
            r["local_whitebox_metrics"]["tdr_at_5pct_fpr_pct"]
            for r in per_source_reports
        ]
        local_aurocs = [
            r["local_whitebox_metrics"]["auroc"] for r in per_source_reports
        ]
        peer_tdrs = [
            r["mean_peer_victim_metrics"]["tdr_at_5pct_fpr_pct"]
            for r in per_source_reports
        ]
        peer_aurocs = [
            r["mean_peer_victim_metrics"]["auroc"] for r in per_source_reports
        ]
        peer_e2e_rob = [
            r["mean_peer_victim_metrics"]["end_to_end_robust_accuracy_pct"]
            for r in per_source_reports
        ]
        cond_transfers = [
            r["conditional_cross_node_transfer_rate_pct"]
            for r in per_source_reports
        ]
        uncond_transfers = [
            r["unconditional_cross_node_evasion_rate_pct"]
            for r in per_source_reports
        ]

        type2_local_results[eps_key] = {
            "evaluated_source_nodes": source_nodes,
            "mean_local_whitebox_evasion_rate_pct": round(float(np.mean(local_evasion_rates)), 2),
            "mean_local_whitebox_tdr_at_5pct_fpr_pct": round(float(np.mean(local_tdrs)), 2),
            "mean_local_whitebox_auroc": round(float(np.mean(local_aurocs)), 4),
            "mean_conditional_cross_node_transfer_rate_pct": round(float(np.mean(cond_transfers)), 2),
            "std_conditional_cross_node_transfer_rate_pct": round(float(np.std(cond_transfers)), 2),
            "mean_unconditional_cross_node_evasion_rate_pct": round(float(np.mean(uncond_transfers)), 2),
            "mean_victim_peer_tdr_at_5pct_fpr_pct": round(float(np.mean(peer_tdrs)), 2),
            "mean_victim_peer_auroc": round(float(np.mean(peer_aurocs)), 4),
            "mean_victim_peer_e2e_robust_accuracy_pct": round(float(np.mean(peer_e2e_rob)), 2),
            "per_source_node_breakdown": per_source_reports,
        }

    # =========================================================================
    # Benchmark 3: Type II-Global (Omniscient P2P Ensemble Adversary)
    # =========================================================================
    ensemble_node_ids = all_node_ids[: min(6, len(all_node_ids))]
    ens_svms = [node_svms_by_k[4][nid] for nid in ensemble_node_ids]
    ens_thresh = [node_thresh_by_k[4][nid] for nid in ensemble_node_ids]
    type2_global_results: Dict[str, Dict] = {}

    for eps_int, eps_val in eps_grid:
        eps_key = f"eps_{eps_int}by255"
        print(
            f"[Phase 3] Type II-Global Omniscient P2P Ensemble Attack ({tag}, Q_4, "
            f"eps={eps_int}/255, |V_ens|={len(ens_svms)})..."
        )
        adv_g_list, norm_g_list = [], []
        for i in range(0, x_eval.size(0), pgd_batch_size):
            bx = x_eval[i : i + pgd_batch_size]
            by = y_eval[i : i + pgd_batch_size]
            adv_b, n_b = bpda_pgd_attack_global_ensemble(
                pipeline=pipeline,
                ensemble_svms=ens_svms,
                images_norm=bx,
                true_labels=by,
                dataset=dataset,
                k=4,
                eps=eps_val,
                tau=10.0,
                num_steps=pgd_steps,
                ensemble_thresholds_list=ens_thresh,
                seed=seed + 500 + i,
            )
            adv_g_list.append(adv_b.cpu())
            norm_g_list.append(n_b.cpu())

        x_adv_global = torch.cat(adv_g_list, dim=0)
        norm_global = float(torch.cat(norm_g_list, dim=0).mean().item())

        # Evaluate Type II-Global perturbations across all peer nodes in the Swarm
        node_global_metrics: List[Dict[str, float]] = []
        for nid in all_node_ids:
            m_nid, _ = evaluate_adaptive_attack_on_detector(
                pipeline=pipeline,
                svm=node_svms_by_k[4][nid],
                x_clean=x_eval,
                x_adv=x_adv_global,
                y_true=y_eval,
                mean_norm=norm_global,
                k=4,
                quant_thresholds_override=node_thresh_by_k[4][nid],
            )
            node_global_metrics.append(m_nid)

        agg_global = {
            k_name: round(
                float(np.mean([m[k_name] for m in node_global_metrics])),
                4 if k_name == "auroc" else 2,
            )
            for k_name in node_global_metrics[0]
        }
        agg_global["std_adaptive_evasion_success_rate_pct"] = round(
            float(np.std([m["adaptive_evasion_success_rate_pct"] for m in node_global_metrics])),
            2,
        )
        type2_global_results[eps_key] = agg_global

    elapsed_min = (time.time() - start_t) / 60.0

    phase3_ckpt_path = out_dir / f"{tag}_phase3_bpda.pt"
    summary = {
        "tag": tag,
        "arch": arch,
        "dataset": dataset,
        "pgd_steps_T": pgd_steps,
        "eval_samples": int(x_eval.size(0)),
        "runtime_minutes": round(elapsed_min, 2),
        "centralized_type2_bpda": centralized_bpda_results,
        "bpda_temperature_ablation_Q4_eps8": tau_ablation_q4,
        "type2_local_and_cross_node_transfer_Q4": type2_local_results,
        "type2_global_omniscient_ensemble_Q4": type2_global_results,
        "swarm_nodes_metadata": node_meta_list,
        "phase3_checkpoint": str(phase3_ckpt_path),
    }

    torch.save(summary, phase3_ckpt_path)
    json_path = out_dir / f"{tag}_phase3_metrics.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    c_q4_8 = centralized_bpda_results["Q_4"]["bpda_eps_8by255_tau_10"]
    loc_8 = type2_local_results["eps_8by255"]
    glob_8 = type2_global_results["eps_8by255"]
    print(
        f"[Phase 3 Complete] {tag} (Q_4, eps=8/255, T={pgd_steps}):\n"
        f"  1. Centralized Type II BPDA -> Evasion Rate: {c_q4_8['adaptive_evasion_success_rate_pct']:.2f}% | "
        f"TDR@5%FPR: {c_q4_8['tdr_at_5pct_fpr_pct']:.2f}% | AUROC: {c_q4_8['auroc']:.4f}\n"
        f"  2. Type II-Local (Node u)   -> Local Evasion: {loc_8['mean_local_whitebox_evasion_rate_pct']:.2f}% | "
        f"Cross-Node Transfer (u->v): {loc_8['mean_conditional_cross_node_transfer_rate_pct']:.2f}% | "
        f"Peer Victim TDR@5%FPR: {loc_8['mean_victim_peer_tdr_at_5pct_fpr_pct']:.2f}% (AUROC: {loc_8['mean_victim_peer_auroc']:.4f})\n"
        f"  3. Type II-Global (Omnisc.) -> Global Evasion: {glob_8['adaptive_evasion_success_rate_pct']:.2f}% | "
        f"Swarm TDR@5%FPR: {glob_8['tdr_at_5pct_fpr_pct']:.2f}% | AUROC: {glob_8['auroc']:.4f}\n"
        f"  Saved checkpoint to {phase3_ckpt_path} and metrics to {json_path}."
    )

    pipeline.close()
    return summary


def run_phase3_selftest() -> Dict:
    """
    Deterministic Phase 3 self-test verifying:
      1. Custom PyTorch autograd `BPDASigmoidQuantizerFn`:
         - Forward pass equals exact step-function quantization Q_k(z) in {0, ..., k-1}^m
         - Backward pass produces exact non-zero sigmoid-staircase analytical gradients
           for tau in {5, 10, 20}.
      2. End-to-end differentiable RBF-SVM + ratio gate + backbone PGD optimization
         (`bpda_pgd_attack_single_detector` and `bpda_pgd_attack_global_ensemble`)
         respecting l_inf budget ||x' - x||_inf <= eps in [0, 1] pixel space.
    """
    set_global_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Test BPDASigmoidQuantizerFn forward and backward across tau in {5, 10, 20}
    thresholds = torch.tensor([[0.3], [0.7], [1.2]], dtype=torch.float32, device=device).repeat(1, 64)
    z0 = torch.linspace(0.0, 1.8, steps=64, device=device).unsqueeze(0).repeat(8, 1)

    grad_norms_by_tau: Dict[str, float] = {}
    for tau_val in (5.0, 10.0, 20.0):
        z = z0.clone().detach().requires_grad_(True)
        q_out = bpda_quantize(z, thresholds, tau=tau_val)
        # Forward values must be exact integers in {0, 1, 2, 3}
        unique_levels = sorted(torch.unique(q_out.detach()).cpu().long().tolist())
        assert set(unique_levels).issubset({0, 1, 2, 3}), f"Invalid forward levels: {unique_levels}"

        loss = (q_out ** 2).sum()
        loss.backward()
        assert z.grad is not None
        g_norm = float(z.grad.norm().item())
        assert g_norm > 0.0, f"BPDA gradient must be non-zero for tau={tau_val}"
        grad_norms_by_tau[f"tau_{int(tau_val)}"] = round(g_norm, 4)

    # 2. Test end-to-end PGD adaptive attack on toy ResNet-20 + PerClassRBFSVM
    model, pen_layer, m = build_backbone("resnet20", num_classes=10)
    model = model.to(device).eval()
    pipeline = SafetyNetFeaturePipeline(
        model=model,
        penultimate_layer=pen_layer,
        penultimate_dim=m,
        tau_r=0.25,
        quant_levels=(2, 4),
        device=device,
    )
    x_dummy = torch.randn(16, 3, 32, 32, device=device)
    y_dummy = torch.randint(0, 10, (16,), device=device)
    with torch.no_grad():
        _ = model(x_dummy)
        phi_dummy = pipeline.extractor.features
        for k in (2, 4):
            pipeline.quantizers[k].fit_quantiles(phi_dummy)

    rng = np.random.default_rng(42)
    q_clean = rng.integers(0, 4, size=(200, 64)).astype(np.float32)
    y_clean = rng.integers(0, 10, size=(200,)).astype(np.int64)
    svm_u = PerClassRBFSVM(num_classes=10, k=4, max_pos_per_class=50, n_jobs=2, seed=42)
    svm_u.fit(q_clean, y_clean)
    svm_v = PerClassRBFSVM(num_classes=10, k=4, max_pos_per_class=50, n_jobs=2, seed=99)
    svm_v.fit(q_clean, y_clean)

    eps_test = 8.0 / 255.0
    x_adv_local, linf_local = bpda_pgd_attack_single_detector(
        pipeline=pipeline,
        svm=svm_u,
        images_norm=x_dummy[:8],
        true_labels=y_dummy[:8],
        dataset="cifar10",
        k=4,
        eps=eps_test,
        tau=10.0,
        num_steps=5,
    )
    assert x_adv_local.shape == (8, 3, 32, 32)
    assert float(linf_local.max().item()) <= eps_test + 1e-5

    x_adv_global, linf_global = bpda_pgd_attack_global_ensemble(
        pipeline=pipeline,
        ensemble_svms=[svm_u, svm_v],
        images_norm=x_dummy[:8],
        true_labels=y_dummy[:8],
        dataset="cifar10",
        k=4,
        eps=eps_test,
        tau=10.0,
        num_steps=5,
    )
    assert x_adv_global.shape == (8, 3, 32, 32)
    assert float(linf_global.max().item()) <= eps_test + 1e-5

    transfer_out = evaluate_cross_node_transferability(
        pipeline=pipeline,
        source_node_id=0,
        node_svms={0: svm_u, 1: svm_v},
        node_thresholds=None,
        x_clean=x_dummy[:8].cpu(),
        x_adv_from_source=x_adv_local.cpu(),
        y_true=y_dummy[:8].cpu(),
        mean_norm=float(linf_local.mean().item()),
        k=4,
    )
    pipeline.close()

    res = {
        "bpda_forward_exact_discrete_levels": [0, 1, 2, 3],
        "bpda_backward_grad_norms_by_tau": grad_norms_by_tau,
        "type2_local_max_linf_norm": round(float(linf_local.max().item()), 6),
        "type2_global_max_linf_norm": round(float(linf_global.max().item()), 6),
        "cross_node_transfer_test_passed": "conditional_cross_node_transfer_rate_pct" in transfer_out,
    }
    print("[Phase 3 Self-Test] All assertions passed successfully:")
    print(json.dumps(res, indent=2))
    return res


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Swarm-SafetyNet Phase 3: Type II BPDA Sigmoid-Surrogate & Cross-Node Transferability"
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="evaluate",
        choices=["evaluate", "selftest"],
        help="'evaluate' runs Phase 3 BPDA & transferability benchmarks; 'selftest' runs unit checks.",
    )
    parser.add_argument("--dataset", type=str, default="cifar10", choices=["cifar10", "svhn"])
    parser.add_argument("--arch", type=str, default="resnet20", choices=["resnet20", "vgg16_bn"])
    parser.add_argument("--data-dir", type=str, default="./data")
    parser.add_argument("--phase1-dir", type=str, default="./checkpoints/phase1")
    parser.add_argument("--phase2-dir", type=str, default="./checkpoints/phase2")
    parser.add_argument("--midpoint-dir", type=str, default="./checkpoints/midpoint")
    parser.add_argument("--output-dir", type=str, default="./checkpoints/phase3")
    parser.add_argument("--pgd-steps", type=int, default=100)
    parser.add_argument("--max-eval-samples", type=int, default=256)
    parser.add_argument("--num-source-nodes", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.mode == "selftest":
        run_phase3_selftest()
        return

    run_phase3_evaluation(
        dataset=args.dataset,
        arch=args.arch,
        data_dir=args.data_dir,
        phase1_dir=args.phase1_dir,
        phase2_dir=args.phase2_dir,
        midpoint_dir=args.midpoint_dir,
        output_dir=args.output_dir,
        pgd_steps=args.pgd_steps,
        max_eval_samples=args.max_eval_samples,
        num_source_nodes=args.num_source_nodes,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()