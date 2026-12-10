#!/usr/bin/env python3
"""
phase5/evaluate_node_scale_comparison.py — Multi-Scale Node Count Comparison (N in {5, 20, 100})
================================================================================================
Course: CSCI 6960 — Security and Privacy in Machine Learning (Fall 2026)
Author: Lorenzo Carta (cartal@rpi.edu, RCS ID: cartal)

Placed in `phase5/` because it evaluates the complete end-to-end Swarm-SafetyNet
pipeline (Isolated Non-IID vs. Prototype Gossip vs. Threshold-Jitter Hardening)
across arbitrary P2P swarm sizes (default: N in {5, 20, 100}) using existing
Phase 1 checkpoints, and writes a side-by-side comparison log file + JSON report.

Example usage (from project root):
    python3 phase5/evaluate_node_scale_comparison.py --mode selftest
    python3 phase5/evaluate_node_scale_comparison.py --arch resnet20 --dataset cifar10 --node-counts 5 20 100
    python3 phase5/evaluate_node_scale_comparison.py --arch vgg16_bn --dataset cifar10 --node-counts 5 20 100 --regimes A B
"""

from __future__ import annotations

import argparse
from datetime import datetime
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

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
from attacks_type1 import deepfool_l2_attack, fgsm_linf_attack
from attacks_type2_bpda import bpda_pgd_attack_single_detector
from swarm_core import (
    DirichletPartitioner,
    P2PTopologyGraph,
    SwarmNodeDetector,
    evaluate_swarm_nodes,
    fit_isolated_node_safetynet,
)
from prototype_gossip import (
    NodeGossipPacket,
    exchange_prototypes_over_p2p,
    extract_node_gossip_packet,
    fit_gossip_aligned_node_safetynet,
)
from threshold_jitter_defense import (
    clone_and_adapt_svm_for_jitter,
    evaluate_jittered_cross_node_transfer,
    generate_jittered_node_thresholds,
)


class DualLogger:
    """Writes every log line simultaneously to stdout and a persistent `.log` file."""

    def __init__(self, log_path: Path) -> None:
        self.log_path = log_path
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._fp = open(log_path, "w", encoding="utf-8")

    def log(self, msg: str = "") -> None:
        print(msg, flush=True)
        self._fp.write(msg + "\n")
        self._fp.flush()

    def close(self) -> None:
        if not self._fp.closed:
            self._fp.close()


def _safe_topo_summary(topo: P2PTopologyGraph, sample_counts: List[int]) -> Dict:
    """Handles both `topo.summary(counts)` (Phase 4) and `topo.summary()` (Midpoint)."""
    try:
        return topo.summary(sample_counts)
    except TypeError:
        return topo.summary()


def load_phase1_pipeline(
    ckpt_path: Path,
    arch: str,
    tau_r: float,
    device: torch.device,
) -> Tuple[SafetyNetFeaturePipeline, Dict]:
    """Loads a Phase 1 checkpoint into a calibrated `SafetyNetFeaturePipeline`."""
    if not ckpt_path.exists():
        raise FileNotFoundError(
            f"Phase 1 checkpoint not found at {ckpt_path}. Run Phase 1 first."
        )
    ckpt = torch.load(ckpt_path, map_location=device)
    model, pen_layer, m = build_backbone(arch, num_classes=10)
    model.load_state_dict(ckpt["model_state_dict"])
    model = model.to(device).eval()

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

    saved_thresholds = ckpt.get("quantizer_thresholds", {})
    for k, q in pipeline.quantizers.items():
        if k in saved_thresholds:
            q.thresholds.copy_(saved_thresholds[k].to(device))
            q.calibrated.fill_(True)
        elif str(k) in saved_thresholds:
            q.thresholds.copy_(saved_thresholds[str(k)].to(device))
            q.calibrated.fill_(True)

    return pipeline, ckpt


@torch.no_grad()
def inspect_tensor_dataset(
    pipeline: SafetyNetFeaturePipeline,
    x_tensor: torch.Tensor,
    batch_size: int = 128,
    include_phi: bool = True,
) -> Dict[str, torch.Tensor]:
    """Runs `pipeline.forward_inspect` in batches over `x_tensor`."""
    device = pipeline.device
    preds_l, ratios_l, q2_l, q4_l, phi_l = [], [], [], [], []
    for i in range(0, x_tensor.size(0), batch_size):
        batch = x_tensor[i : i + batch_size].to(device)
        out = pipeline.forward_inspect(batch)
        preds_l.append(out["pred_class"].cpu())
        ratios_l.append(out["ratio"].cpu())
        q2_l.append(out["q_2"].cpu())
        q4_l.append(out["q_4"].cpu())
        if include_phi:
            phi_l.append(out["phi"].cpu())
    res = {
        "preds": torch.cat(preds_l, dim=0),
        "ratios": torch.cat(ratios_l, dim=0),
        "q_2": torch.cat(q2_l, dim=0),
        "q_4": torch.cat(q4_l, dim=0),
    }
    if include_phi:
        res["phi"] = torch.cat(phi_l, dim=0)
    return res


def extract_full_calib_pool(
    pipeline: SafetyNetFeaturePipeline,
    calib_loader: DataLoader,
    dataset: str,
    max_clean_pool: int = 50000,
    max_adv_pool: int = 4000,
    calib_fgsm_eps: float = 4.0 / 255.0,
) -> Dict[str, torch.Tensor]:
    """
    Extracts quantized ReLU activations once so all node counts (e.g., N=5, 20, 100)
    can slice into the same calibration pool without redundant GPU passes.
    Using up to 50,000 clean samples ensures Regime A at N=100 still yields ~500 samples/node.
    """
    device = pipeline.device
    q2_c, q4_c, y_c, preds_c, ratios_c = [], [], [], [], []
    q2_a, q4_a, preds_a = [], [], []
    seen_c = 0
    seen_a = 0

    for images, targets in calib_loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        with torch.no_grad():
            out_c = pipeline.forward_inspect(images)
            q2_c.append(out_c["q_2"].cpu())
            q4_c.append(out_c["q_4"].cpu())
            y_c.append(targets.cpu())
            preds_c.append(out_c["pred_class"].cpu())
            ratios_c.append(out_c["ratio"].cpu())
            seen_c += int(targets.size(0))

        if seen_a < max_adv_pool:
            adv_imgs, _ = fgsm_linf_attack(
                pipeline.model, images, targets, dataset=dataset, eps=calib_fgsm_eps
            )
            with torch.no_grad():
                out_a = pipeline.forward_inspect(adv_imgs)
                mis_mask = ~out_a["pred_class"].eq(targets)
                if int(mis_mask.sum().item()) == 0:
                    mis_mask = torch.ones_like(targets, dtype=torch.bool)
                q2_a.append(out_a["q_2"][mis_mask].cpu())
                q4_a.append(out_a["q_4"][mis_mask].cpu())
                preds_a.append(out_a["pred_class"][mis_mask].cpu())
                seen_a += int(mis_mask.sum().item())

        if seen_c >= max_clean_pool and seen_a >= max_adv_pool:
            break

    return {
        "q_2_clean": torch.cat(q2_c, dim=0)[:max_clean_pool],
        "q_4_clean": torch.cat(q4_c, dim=0)[:max_clean_pool],
        "y_clean": torch.cat(y_c, dim=0)[:max_clean_pool],
        "preds_clean": torch.cat(preds_c, dim=0)[:max_clean_pool],
        "ratios_clean": torch.cat(ratios_c, dim=0)[:max_clean_pool],
        "q_2_adv": torch.cat(q2_a, dim=0)[:max_adv_pool],
        "q_4_adv": torch.cat(q4_a, dim=0)[:max_adv_pool],
        "preds_adv": torch.cat(preds_a, dim=0)[:max_adv_pool],
    }


def split_val_and_test_from_loader(
    test_loader: DataLoader,
    val_samples: int = 1200,
    eval_samples: int = 1000,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Splits `test_loader` into disjoint validation and test evaluation slices."""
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


def evaluate_bpda_transfer_at_sigma(
    pipeline: SafetyNetFeaturePipeline,
    gossip_detectors: List[SwarmNodeDetector],
    val_phi_corr: torch.Tensor,
    val_preds_corr: torch.Tensor,
    val_ratios_corr: torch.Tensor,
    x_bpda: torch.Tensor,
    y_bpda: torch.Tensor,
    dataset: str,
    arch: str,
    sigma_t: float,
    base_target_frr: float,
    eps: float = 8.0 / 255.0,
    pgd_steps: int = 80,
    num_source_nodes: int = 2,
    seed: int = 42,
) -> Dict[str, float]:
    """
    Applies per-node threshold jitter `sigma_t` to the evaluated Swarm-SafetyNet peers,
    crafts Type II-Local BPDA perturbations on `num_source_nodes` compromised nodes,
    and measures cross-node transferability (u -> v), victim TDR@5%FPR, and AUROC.
    """
    node_ids = sorted([d.node_id for d in gossip_detectors])
    base_svms = {d.node_id: d.svm_by_k[4] for d in gossip_detectors}
    base_thresh_q4 = pipeline.quantizers[4].thresholds.detach().cpu().clone()

    thresh_map = generate_jittered_node_thresholds(
        base_thresh_q4,
        num_nodes=max(node_ids) + 1,
        sigma_t=sigma_t,
        seed=seed + 700,
    )

    adapted_svms: Dict[int, PerClassRBFSVM] = {}
    for nid in node_ids:
        t_nid = thresh_map[nid]
        q_val_nid = (val_phi_corr.unsqueeze(1) >= t_nid.unsqueeze(0)).float().sum(dim=1)
        adapted_svms[nid] = clone_and_adapt_svm_for_jitter(
            base_svms[nid],
            sigma_t=sigma_t,
            val_q_clean_jittered=q_val_nid,
            val_preds_clean=val_preds_corr,
            val_ratios_clean=val_ratios_corr,
            base_target_frr=base_target_frr,
        )

    source_nodes = node_ids[: min(num_source_nodes, len(node_ids))]
    pgd_batch_size = 64 if arch.lower().startswith("vgg") else 128

    src_reports = []
    for sid in source_nodes:
        adv_l, norm_l = [], []
        for i in range(0, x_bpda.size(0), pgd_batch_size):
            bx = x_bpda[i : i + pgd_batch_size]
            by = y_bpda[i : i + pgd_batch_size]
            adv_b, n_b = bpda_pgd_attack_single_detector(
                pipeline=pipeline,
                svm=adapted_svms[sid],
                images_norm=bx,
                true_labels=by,
                dataset=dataset,
                k=4,
                eps=eps,
                tau=10.0,
                num_steps=pgd_steps,
                quant_thresholds_override=thresh_map[sid],
                seed=seed + sid + i,
            )
            adv_l.append(adv_b.cpu())
            norm_l.append(n_b.cpu())

        x_adv_u = torch.cat(adv_l, dim=0)
        norm_u = float(torch.cat(norm_l, dim=0).mean().item())

        rep = evaluate_jittered_cross_node_transfer(
            pipeline=pipeline,
            source_node_id=sid,
            source_svm=adapted_svms[sid],
            source_thresholds=thresh_map[sid],
            victim_svms=adapted_svms,
            victim_thresholds=thresh_map,
            x_clean=x_bpda,
            x_adv_from_source=x_adv_u,
            y_true=y_bpda,
            mean_norm=norm_u,
            sigma_t=sigma_t,
            k=4,
        )
        src_reports.append(rep)

    return {
        "sigma_t": sigma_t,
        "victim_clean_frr_pct": round(
            float(np.mean([r["mean_peer_victim_metrics"]["clean_frr_pct"] for r in src_reports])), 2
        ),
        "victim_eff_clean_acc_pct": round(
            float(
                np.mean(
                    [r["mean_peer_victim_metrics"]["effective_clean_accuracy_pct"] for r in src_reports]
                )
            ),
            2,
        ),
        "cond_cross_node_transfer_pct": round(
            float(np.mean([r["conditional_cross_node_transfer_rate_pct"] for r in src_reports])), 2
        ),
        "uncond_cross_node_evasion_pct": round(
            float(np.mean([r["unconditional_cross_node_evasion_rate_pct"] for r in src_reports])), 2
        ),
        "victim_tdr_at_5pct_fpr_pct": round(
            float(
                np.mean(
                    [r["mean_peer_victim_metrics"]["tdr_at_5pct_fpr_pct"] for r in src_reports]
                )
            ),
            2,
        ),
        "victim_auroc": round(
            float(np.mean([r["mean_peer_victim_metrics"]["auroc"] for r in src_reports])), 4
        ),
    }


def evaluate_single_node_count(
    num_nodes: int,
    regime: str,
    alpha: float,
    topology: str,
    p_conn: float,
    e_gossip: int,
    m_med: int,
    sigma_values: Sequence[float],
    pipeline: SafetyNetFeaturePipeline,
    pool: Dict[str, torch.Tensor],
    val_out: Dict[str, torch.Tensor],
    y_val: torch.Tensor,
    clean_eval_out: Dict[str, torch.Tensor],
    y_eval: torch.Tensor,
    attack_eval_outs: Dict[str, Tuple[Dict[str, torch.Tensor], float]],
    x_bpda: torch.Tensor,
    y_bpda: torch.Tensor,
    dataset: str,
    arch: str,
    tau_r: float,
    target_frr: float,
    max_evaluated_nodes: int,
    pgd_steps: int,
    num_source_nodes: int,
    skip_bpda: bool,
    seed: int,
    logger: DualLogger,
) -> Dict:
    """
    Evaluates one (regime, N) configuration across:
      1. Isolated Non-IID Local SafetyNet (no prototype gossip)
      2. Swarm-SafetyNet Quantized Prototype & Medoid Gossip (m_med)
      3. Cross-Node Type II BPDA Transferability across `sigma_values` (e.g. 0.00 and 0.20)
    """
    t0 = time.time()
    logger.log(
        f"\n[Node-Scale] Running Regime={regime} | N={num_nodes} | alpha={alpha} | "
        f"topology={topology} (p={p_conn}) | m_med={m_med} | E_gossip={e_gossip}"
    )

    partitioner = DirichletPartitioner(
        num_nodes=num_nodes,
        alpha=alpha,
        num_classes=10,
        regime=regime,
        fixed_samples_per_node=1000,
        seed=seed + num_nodes,
    )
    node_indices, node_stats, part_summary = partitioner.partition(pool["y_clean"])
    topo = P2PTopologyGraph(
        num_nodes=num_nodes, topology=topology, p_conn=p_conn, seed=seed + num_nodes
    )
    topo_summary = _safe_topo_summary(topo, [s.num_samples for s in node_stats])

    # 1. Extract & exchange quantized prototype packets across ALL N nodes
    packets_by_k: Dict[int, Dict[int, NodeGossipPacket]] = {2: {}, 4: {}}
    for nid in range(num_nodes):
        idx_t = torch.from_numpy(node_indices[nid]).long()
        corr_local = pool["preds_clean"][idx_t].eq(pool["y_clean"][idx_t])
        idx_corr = idx_t[corr_local] if int(corr_local.sum().item()) >= 10 else idx_t
        for k in (2, 4):
            packets_by_k[k][nid] = extract_node_gossip_packet(
                node_id=nid,
                q_clean_node=pool[f"q_{k}_clean"][idx_corr],
                y_clean_node=pool["y_clean"][idx_corr],
                k=k,
                m_med=m_med,
                num_classes=10,
                seed=seed + nid,
            )

    received_by_k: Dict[int, Dict[int, Dict[int, NodeGossipPacket]]] = {}
    bw_by_k: Dict[str, Dict[str, float]] = {}
    for k in (2, 4):
        rec_k, bw_k = exchange_prototypes_over_p2p(
            node_packets=packets_by_k[k],
            topology_graph=topo,
            e_gossip=e_gossip,
            total_local_epochs=20,
        )
        received_by_k[k] = rec_k
        bw_by_k[f"Q_{k}"] = bw_k

    # 2. Fit Isolated & Gossip-Aligned SafetyNet detectors on a representative subset of nodes
    eval_node_ids = list(range(min(num_nodes, max_evaluated_nodes)))
    isolated_detectors: List[SwarmNodeDetector] = []
    gossip_detectors: List[SwarmNodeDetector] = []
    n_adv_total = int(pool["q_4_adv"].size(0))
    rng = np.random.default_rng(seed + 131 + num_nodes)

    for nid in eval_node_ids:
        idx_t = torch.from_numpy(node_indices[nid]).long()
        corr_local = pool["preds_clean"][idx_t].eq(pool["y_clean"][idx_t])
        idx_corr = idx_t[corr_local] if int(corr_local.sum().item()) >= 20 else idx_t
        adv_sub_idx = torch.from_numpy(
            rng.choice(n_adv_total, size=min(600, n_adv_total), replace=False)
        ).long()

        q_clean_node = {
            2: pool["q_2_clean"][idx_corr],
            4: pool["q_4_clean"][idx_corr],
        }
        q_adv_node = {
            2: pool["q_2_adv"][adv_sub_idx],
            4: pool["q_4_adv"][adv_sub_idx],
        }

        iso_det = fit_isolated_node_safetynet(
            node_id=nid,
            part_stats=node_stats[nid],
            q_clean_node=q_clean_node,
            y_clean_node=pool["y_clean"][idx_corr],
            ratio_clean_node=pool["ratios_clean"][idx_corr],
            q_adv_node=q_adv_node,
            pred_adv_node=pool["preds_adv"][adv_sub_idx],
            val_out=val_out,
            y_val=y_val,
            tau_r=tau_r,
            target_centralized_frr=target_frr,
            quant_levels=(2, 4),
            seed=seed,
        )
        isolated_detectors.append(iso_det)

        gos_det = fit_gossip_aligned_node_safetynet(
            node_id=nid,
            part_stats=node_stats[nid],
            q_clean_node=q_clean_node,
            y_clean_node=pool["y_clean"][idx_corr],
            ratio_clean_node=pool["ratios_clean"][idx_corr],
            q_adv_node=q_adv_node,
            pred_adv_node=pool["preds_adv"][adv_sub_idx],
            received_packets_by_k={2: received_by_k[2][nid], 4: received_by_k[4][nid]},
            val_out=val_out,
            y_val=y_val,
            tau_r=tau_r,
            target_centralized_frr=target_frr,
            m_med=m_med,
            quant_levels=(2, 4),
            seed=seed,
        )
        gossip_detectors.append(gos_det)

    iso_q4 = evaluate_swarm_nodes(
        node_detectors=isolated_detectors,
        clean_out=clean_eval_out,
        y_eval=y_eval,
        attack_outs=attack_eval_outs,
        k=4,
    )
    gossip_q4 = evaluate_swarm_nodes(
        node_detectors=gossip_detectors,
        clean_out=clean_eval_out,
        y_eval=y_eval,
        attack_outs=attack_eval_outs,
        k=4,
    )

    # 3. Evaluate Type II-Local BPDA Cross-Node Transferability (unjittered vs. jittered)
    bpda_by_sigma: Dict[str, Dict[str, float]] = {}
    if not skip_bpda:
        val_corr_mask = val_out["preds"].eq(y_val)
        val_phi_corr = val_out["phi"][val_corr_mask]
        val_preds_corr = val_out["preds"][val_corr_mask]
        val_ratios_corr = val_out["ratios"][val_corr_mask]

        for sigma_t in sigma_values:
            s_key = f"sigma_{sigma_t:.2f}"
            logger.log(
                f"  -> Evaluating Type II-Local BPDA transfer at N={num_nodes}, sigma_t={sigma_t:.2f}..."
            )
            bpda_by_sigma[s_key] = evaluate_bpda_transfer_at_sigma(
                pipeline=pipeline,
                gossip_detectors=gossip_detectors,
                val_phi_corr=val_phi_corr,
                val_preds_corr=val_preds_corr,
                val_ratios_corr=val_ratios_corr,
                x_bpda=x_bpda,
                y_bpda=y_bpda,
                dataset=dataset,
                arch=arch,
                sigma_t=sigma_t,
                base_target_frr=target_frr,
                eps=8.0 / 255.0,
                pgd_steps=pgd_steps,
                num_source_nodes=num_source_nodes,
                seed=seed + num_nodes,
            )

    elapsed_s = time.time() - t0
    bw_q4 = bw_by_k["Q_4"]["p2p_bandwidth_kb_per_node_per_round"]
    mean_samples = float(np.mean([s.num_samples for s in node_stats]))

    logger.log(
        f"  [Done N={num_nodes} ({regime}) in {elapsed_s:.1f}s] "
        f"Mean Samples/Node={mean_samples:.1f} | JSD={part_summary['mean_jsd_to_uniform']:.4f} | "
        f"Isolated FRR={iso_q4['mean_isolated_clean_frr_pct']:.2f}% (EffAcc={iso_q4['mean_effective_clean_accuracy_pct']:.2f}%) -> "
        f"Gossip FRR={gossip_q4['mean_isolated_clean_frr_pct']:.2f}% (EffAcc={gossip_q4['mean_effective_clean_accuracy_pct']:.2f}%) | "
        f"BW={bw_q4:.2f} KB/round"
    )
    for s_key, bm in bpda_by_sigma.items():
        logger.log(
            f"    {s_key}: Victim FRR={bm['victim_clean_frr_pct']:.2f}% | "
            f"Cross-Node Transfer={bm['cond_cross_node_transfer_pct']:.2f}% | "
            f"Victim TDR@5%={bm['victim_tdr_at_5pct_fpr_pct']:.2f}% | "
            f"Victim AUROC={bm['victim_auroc']:.4f}"
        )

    return {
        "num_nodes": num_nodes,
        "regime": regime,
        "alpha": alpha,
        "topology": topology,
        "p_conn": p_conn,
        "m_med": m_med,
        "e_gossip": e_gossip,
        "mean_samples_per_node": round(mean_samples, 1),
        "evaluated_nodes_count": len(eval_node_ids),
        "partition_summary": part_summary,
        "topology_summary": topo_summary,
        "bandwidth_by_k": bw_by_k,
        "isolated_Q4": iso_q4,
        "swarm_safetynet_Q4": gossip_q4,
        "bpda_transfer_by_sigma_eps8": bpda_by_sigma,
        "runtime_seconds": round(elapsed_s, 1),
    }


def format_comparison_table(
    results: List[Dict], sigma_values: Sequence[float]
) -> str:
    """Formats a clean side-by-side comparison table for the log file."""
    lines = []
    sep = "=" * 126
    lines.append("\n" + sep)
    lines.append("NODE-SCALE COMPARISON SUMMARY TABLE (Q_4, alpha=0.1)")
    lines.append(sep)
    header = (
        f"{'Reg':<4} {'N':>4} {'Samp/N':>7} {'JSD':>6} | "
        f"{'Iso FRR':>8} {'Iso Eff':>8} | "
        f"{'Gos FRR':>8} {'Gos Eff':>8} {'BW(KB)':>7}"
    )
    for s in sigma_values:
        header += f" | {f's={s:.2f} Tr%':>10} {f's={s:.2f} AUC':>10}"
    lines.append(header)
    lines.append("-" * len(header))

    for r in results:
        iso = r["isolated_Q4"]
        gos = r["swarm_safetynet_Q4"]
        bw = r["bandwidth_by_k"]["Q_4"]["p2p_bandwidth_kb_per_node_per_round"]
        row = (
            f"{r['regime']:<4} {r['num_nodes']:>4d} {r['mean_samples_per_node']:>7.1f} "
            f"{r['partition_summary']['mean_jsd_to_uniform']:>6.4f} | "
            f"{iso['mean_isolated_clean_frr_pct']:>7.2f}% {iso['mean_effective_clean_accuracy_pct']:>7.2f}% | "
            f"{gos['mean_isolated_clean_frr_pct']:>7.2f}% {gos['mean_effective_clean_accuracy_pct']:>7.2f}% "
            f"{bw:>7.2f}"
        )
        for s in sigma_values:
            s_key = f"sigma_{s:.2f}"
            bm = r["bpda_transfer_by_sigma_eps8"].get(s_key)
            if bm is not None:
                row += f" | {bm['cond_cross_node_transfer_pct']:>9.2f}% {bm['victim_auroc']:>10.4f}"
            else:
                row += f" | {'N/A':>10} {'N/A':>10}"
        lines.append(row)

    lines.append(sep + "\n")
    return "\n".join(lines)


def run_scale_comparison(args: argparse.Namespace) -> Dict:
    """Runs the full multi-scale comparison across `--node-counts` and writes log + JSON."""
    set_global_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tag = f"{args.arch.lower()}_{args.dataset.lower()}"
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    log_dir = Path(args.log_dir)
    log_path = log_dir / f"node_scale_{tag}_{timestamp}.log"
    logger = DualLogger(log_path)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    target_frr = (
        args.target_frr
        if args.target_frr is not None
        else (0.0722 if args.dataset.lower() == "cifar10" else 0.0650)
    )

    logger.log("=" * 80)
    logger.log(f"Swarm-SafetyNet Multi-Scale Node Comparison | Model: {tag} | Device: {device}")
    logger.log(
        f"Node Counts: {args.node_counts} | Regimes: {args.regimes} | alpha={args.alpha} | "
        f"Topology: {args.topology} (p={args.p_conn}) | m_med={args.m_med} | "
        f"Sigmas: {args.sigmas} | Target FRR: {target_frr*100:.2f}%"
    )
    logger.log(f"Log file: {log_path}")
    logger.log("=" * 80)

    start_all = time.time()
    p1_ckpt = Path(args.phase1_dir) / f"{tag}_phase1.pt"
    pipeline, _ = load_phase1_pipeline(
        p1_ckpt, arch=args.arch, tau_r=args.tau_r, device=device
    )

    _, calib_loader, test_loader = build_dataloaders(
        dataset=args.dataset,
        data_dir=args.data_dir,
        batch_size=128,
        num_workers=0,
        download=True,
    )

    logger.log(f"[Setup] Extracting calibration pool (up to {args.max_clean_pool} clean samples)...")
    pool = extract_full_calib_pool(
        pipeline=pipeline,
        calib_loader=calib_loader,
        dataset=args.dataset,
        max_clean_pool=args.max_clean_pool,
        max_adv_pool=4000,
    )

    x_val, y_val, x_eval, y_eval = split_val_and_test_from_loader(
        test_loader, val_samples=1200, eval_samples=args.max_eval_samples
    )
    val_out = inspect_tensor_dataset(pipeline, x_val, batch_size=128, include_phi=True)
    clean_eval_out = inspect_tensor_dataset(pipeline, x_eval, batch_size=128, include_phi=True)

    logger.log("[Setup] Crafting Type I (FGSM 8/255, DeepFool l_2) evaluation batches once...")
    fgsm_batches, fgsm_norms = [], []
    for i in range(0, x_eval.size(0), 128):
        b_img = x_eval[i : i + 128].to(device)
        b_tgt = y_eval[i : i + 128].to(device)
        adv_b, n_b = fgsm_linf_attack(
            pipeline.model, b_img, b_tgt, dataset=args.dataset, eps=8.0 / 255.0
        )
        fgsm_batches.append(adv_b.cpu())
        fgsm_norms.append(n_b.cpu())
    fgsm_out = inspect_tensor_dataset(
        pipeline, torch.cat(fgsm_batches, dim=0), batch_size=128, include_phi=True
    )

    df_batches, df_norms = [], []
    for i in range(0, x_eval.size(0), 64):
        b_img = x_eval[i : i + 64].to(device)
        adv_b, n_b = deepfool_l2_attack(
            pipeline.model, b_img, dataset=args.dataset, num_classes=10, max_iter=40
        )
        df_batches.append(adv_b.cpu())
        df_norms.append(n_b.cpu())
    df_out = inspect_tensor_dataset(
        pipeline, torch.cat(df_batches, dim=0), batch_size=128, include_phi=True
    )

    attack_eval_outs = {
        "fgsm_linf_8by255": (fgsm_out, float(torch.cat(fgsm_norms, dim=0).mean().item())),
        "deepfool_l2": (df_out, float(torch.cat(df_norms, dim=0).mean().item())),
    }

    bpda_n = min(args.bpda_eval_samples, int(x_eval.size(0)))
    x_bpda, y_bpda = x_eval[:bpda_n], y_eval[:bpda_n]

    all_results: List[Dict] = []
    for regime in args.regimes:
        for n_nodes in args.node_counts:
            res = evaluate_single_node_count(
                num_nodes=n_nodes,
                regime=regime,
                alpha=args.alpha,
                topology=args.topology,
                p_conn=args.p_conn,
                e_gossip=args.e_gossip,
                m_med=args.m_med,
                sigma_values=args.sigmas,
                pipeline=pipeline,
                pool=pool,
                val_out=val_out,
                y_val=y_val,
                clean_eval_out=clean_eval_out,
                y_eval=y_eval,
                attack_eval_outs=attack_eval_outs,
                x_bpda=x_bpda,
                y_bpda=y_bpda,
                dataset=args.dataset,
                arch=args.arch,
                tau_r=args.tau_r,
                target_frr=target_frr,
                max_evaluated_nodes=args.max_evaluated_nodes,
                pgd_steps=args.pgd_steps,
                num_source_nodes=args.num_source_nodes,
                skip_bpda=args.skip_bpda,
                seed=args.seed,
                logger=logger,
            )
            all_results.append(res)

    table_str = format_comparison_table(
        all_results, sigma_values=[] if args.skip_bpda else args.sigmas
    )
    logger.log(table_str)

    elapsed_min = (time.time() - start_all) / 60.0
    summary = {
        "tag": tag,
        "arch": args.arch,
        "dataset": args.dataset,
        "node_counts": args.node_counts,
        "regimes": args.regimes,
        "alpha": args.alpha,
        "topology": args.topology,
        "p_conn": args.p_conn,
        "m_med": args.m_med,
        "e_gossip": args.e_gossip,
        "sigmas": args.sigmas,
        "target_frr_pct": round(target_frr * 100.0, 2),
        "runtime_minutes": round(elapsed_min, 2),
        "log_file": str(log_path),
        "results": all_results,
    }

    json_path = out_dir / f"{tag}_node_scale_{timestamp}.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    logger.log(f"[Complete] Saved comparison JSON to {json_path} and log to {log_path} ({elapsed_min:.2f} min).")
    logger.close()
    pipeline.close()
    return summary


def run_selftest(node_counts: Sequence[int]) -> Dict:
    """Quick unit self-test verifying partitioning, topology, and gossip at N in {5, 20, 100}."""
    set_global_seed(42)
    rng = np.random.default_rng(42)
    dummy_y = rng.integers(0, 10, size=(20000,), dtype=np.int64)
    dummy_q = rng.integers(0, 4, size=(20000, 64)).astype(np.float32)

    checks = {}
    for n_nodes in node_counts:
        part = DirichletPartitioner(
            num_nodes=n_nodes, alpha=0.1, num_classes=10, regime="A", seed=42 + n_nodes
        )
        node_idx, node_stats, p_sum = part.partition(dummy_y)
        assert len(node_idx) == n_nodes
        topo = P2PTopologyGraph(
            num_nodes=n_nodes, topology="erdos_renyi", p_conn=0.5, seed=42 + n_nodes
        )
        pkts = {
            nid: extract_node_gossip_packet(
                node_id=nid,
                q_clean_node=dummy_q[node_idx[nid]],
                y_clean_node=dummy_y[node_idx[nid]],
                k=4,
                m_med=5,
                num_classes=10,
                seed=42 + nid,
            )
            for nid in range(n_nodes)
        }
        _, bw = exchange_prototypes_over_p2p(
            pkts, topo, e_gossip=5, total_local_epochs=20
        )
        checks[f"N_{n_nodes}"] = {
            "mean_samples_per_node": round(float(np.mean([s.num_samples for s in node_stats])), 1),
            "mean_jsd": p_sum["mean_jsd_to_uniform"],
            "bw_kb_per_round": bw["p2p_bandwidth_kb_per_node_per_round"],
        }

    print("[Node-Scale Self-Test] All assertions passed successfully:")
    print(json.dumps(checks, indent=2))
    return checks


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Swarm-SafetyNet Multi-Scale Node Count Comparison (e.g., N in {5, 20, 100})"
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="evaluate",
        choices=["evaluate", "selftest"],
        help="'evaluate' runs the node-scale comparison; 'selftest' verifies N={5,20,100} plumbing.",
    )
    parser.add_argument("--dataset", type=str, default="cifar10", choices=["cifar10", "svhn"])
    parser.add_argument("--arch", type=str, default="resnet20", choices=["resnet20", "vgg16_bn"])
    parser.add_argument("--node-counts", type=int, nargs="+", default=[5, 20, 100])
    parser.add_argument("--regimes", type=str, nargs="+", default=["A"], choices=["A", "B"])
    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument(
        "--topology",
        type=str,
        default="erdos_renyi",
        choices=["clique", "ring", "erdos_renyi"],
    )
    parser.add_argument("--p-conn", type=float, default=0.5)
    parser.add_argument("--e-gossip", type=int, default=5)
    parser.add_argument("--m-med", type=int, default=5)
    parser.add_argument("--sigmas", type=float, nargs="+", default=[0.00, 0.20])
    parser.add_argument("--skip-bpda", action="store_true", help="Skip Type II BPDA transfer for faster FRR-only runs.")
    parser.add_argument("--data-dir", type=str, default="./data")
    parser.add_argument("--phase1-dir", type=str, default="./checkpoints/phase1")
    parser.add_argument("--output-dir", type=str, default="./checkpoints/phase5_scale")
    parser.add_argument("--log-dir", type=str, default="./logs/phase5_scale")
    parser.add_argument("--tau-r", type=float, default=0.25)
    parser.add_argument("--target-frr", type=float, default=None)
    parser.add_argument("--max-clean-pool", type=int, default=50000)
    parser.add_argument("--max-eval-samples", type=int, default=1000)
    parser.add_argument("--bpda-eval-samples", type=int, default=192)
    parser.add_argument("--max-evaluated-nodes", type=int, default=8)
    parser.add_argument("--num-source-nodes", type=int, default=2)
    parser.add_argument("--pgd-steps", type=int, default=80)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.mode == "selftest":
        run_selftest(args.node_counts)
        return
    run_scale_comparison(args)


if __name__ == "__main__":
    main()