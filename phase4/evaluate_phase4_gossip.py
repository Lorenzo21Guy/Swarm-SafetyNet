#!/usr/bin/env python3
"""
phase4/evaluate_phase4_gossip.py — Phase 4 Swarm-SafetyNet Summary & Medoid Gossip Benchmark
============================================================================================
Course: CSCI 6960 — Security and Privacy in Machine Learning (Fall 2026)
Author: Lorenzo Carta (cartal@rpi.edu, RCS ID: cartal)

Executes Week 5 & Week 6 (Phase 4) deliverables:
1. Five-System Comparison & Medoid Ablation at N=20, alpha=0.1 using an
   identical validation FRR calibration target across all compared detectors.
2. Regime A vs. Regime B Scaling Sweeps across N in {5, 10, 20, 50}.
3. P2P Communication & Topology Ablations (E_gossip, Topology, Dirichlet alpha).
4. RQ2 Robustness-Transferability Trade-Off Evaluation (sigma_t = 0).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import torch
from torch.utils.data import DataLoader

from datasets import build_dataloaders, set_global_seed
from models import build_backbone
from safetynet_core import SafetyNetFeaturePipeline
from attacks_type1 import deepfool_l2_attack, fgsm_linf_attack
from attacks_type2_bpda import (
    bpda_pgd_attack_single_detector,
    evaluate_cross_node_transferability,
)
from swarm_core import (
    DirichletPartitioner,
    P2PTopologyGraph,
    SwarmNodeDetector,
    evaluate_swarm_nodes,
)
from prototype_gossip import (
    ContinuousMahalanobisDetector,
    NodeGossipPacket,
    exchange_prototypes_over_p2p,
    extract_node_gossip_packet,
    fit_gossip_aligned_node_safetynet,
)


def load_phase1_pipeline(
    ckpt_path: Path,
    arch: str,
    tau_r: float,
    device: torch.device,
) -> Tuple[SafetyNetFeaturePipeline, Dict]:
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
    include_phi: bool = False,
) -> Dict[str, torch.Tensor]:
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
    max_clean_pool: int = 25000,
    max_adv_pool: int = 4000,
    calib_fgsm_eps: float = 4.0 / 255.0,
) -> Dict[str, torch.Tensor]:
    device = pipeline.device
    phi_c, q2_c, q4_c, y_c, preds_c, ratios_c = [], [], [], [], [], []
    q2_a, q4_a, preds_a = [], [], []
    seen_c = 0
    seen_a = 0

    for images, targets in calib_loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        with torch.no_grad():
            out_c = pipeline.forward_inspect(images)
            phi_c.append(out_c["phi"].cpu())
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
        "phi_clean": torch.cat(phi_c, dim=0)[:max_clean_pool],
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
    val_samples: int = 1500,
    eval_samples: int = 1000,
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


def run_gossip_swarm_experiment(
    num_nodes: int,
    alpha: float,
    regime: str,
    topology: str,
    p_conn: float,
    e_gossip: int,
    m_med: int,
    pool: Dict[str, torch.Tensor],
    val_out: Dict[str, torch.Tensor],
    y_val: torch.Tensor,
    clean_eval_out: Dict[str, torch.Tensor],
    y_eval: torch.Tensor,
    attack_eval_outs: Dict[str, Tuple[Dict[str, torch.Tensor], float]],
    tau_r: float = 0.25,
    target_centralized_frr: float = 0.0722,
    max_evaluated_nodes: int = 8,
    seed: int = 42,
) -> Tuple[Dict, List[SwarmNodeDetector], Dict[int, Dict[int, NodeGossipPacket]]]:
    """Executes a single Swarm-SafetyNet configuration."""
    partitioner = DirichletPartitioner(
        num_nodes=num_nodes,
        alpha=alpha,
        num_classes=10,
        regime=regime,
        fixed_samples_per_node=1000,
        seed=seed,
    )
    node_indices, node_stats, part_summary = partitioner.partition(pool["y_clean"])
    topo = P2PTopologyGraph(
        num_nodes=num_nodes, topology=topology, p_conn=p_conn, seed=seed
    )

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

    eval_node_ids = list(range(min(num_nodes, max_evaluated_nodes)))
    node_detectors: List[SwarmNodeDetector] = []
    n_adv_total = int(pool["q_4_adv"].size(0))
    rng = np.random.default_rng(seed + 131)

    for nid in eval_node_ids:
        idx_t = torch.from_numpy(node_indices[nid]).long()
        corr_local = pool["preds_clean"][idx_t].eq(pool["y_clean"][idx_t])
        idx_corr = idx_t[corr_local] if int(corr_local.sum().item()) >= 20 else idx_t

        adv_sub_idx = torch.from_numpy(
            rng.choice(n_adv_total, size=min(600, n_adv_total), replace=False)
        ).long()

        detector = fit_gossip_aligned_node_safetynet(
            node_id=nid,
            part_stats=node_stats[nid],
            q_clean_node={
                2: pool["q_2_clean"][idx_corr],
                4: pool["q_4_clean"][idx_corr],
            },
            y_clean_node=pool["y_clean"][idx_corr],
            ratio_clean_node=pool["ratios_clean"][idx_corr],
            q_adv_node={
                2: pool["q_2_adv"][adv_sub_idx],
                4: pool["q_4_adv"][adv_sub_idx],
            },
            pred_adv_node=pool["preds_adv"][adv_sub_idx],
            received_packets_by_k={2: received_by_k[2][nid], 4: received_by_k[4][nid]},
            val_out=val_out,
            y_val=y_val,
            tau_r=tau_r,
            target_centralized_frr=target_centralized_frr,
            m_med=m_med,
            quant_levels=(2, 4),
            seed=seed,
        )
        node_detectors.append(detector)

    metrics_q4 = evaluate_swarm_nodes(
        node_detectors=node_detectors,
        clean_out=clean_eval_out,
        y_eval=y_eval,
        attack_outs=attack_eval_outs,
        k=4,
    )
    metrics_q2 = evaluate_swarm_nodes(
        node_detectors=node_detectors,
        clean_out=clean_eval_out,
        y_eval=y_eval,
        attack_outs=attack_eval_outs,
        k=2,
    )

    result = {
        "partition_summary": part_summary,
        "topology_summary": topo.summary([s.num_samples for s in node_stats]),
        "m_med": int(m_med),
        "e_gossip_epochs": int(e_gossip),
        "bandwidth_by_k": bw_by_k,
        "Q_4": metrics_q4,
        "Q_2": metrics_q2,
    }
    return result, node_detectors, packets_by_k


def evaluate_type2_transfer_on_detectors(
    pipeline: SafetyNetFeaturePipeline,
    node_detectors: List[SwarmNodeDetector],
    x_eval: torch.Tensor,
    y_eval: torch.Tensor,
    dataset: str,
    eps: float = 8.0 / 255.0,
    pgd_steps: int = 60,
    max_samples: int = 192,
    seed: int = 42,
) -> Dict[str, float]:
    """
    Evaluates RQ2 (Cross-Node Type II-Local Adaptive Transferability u -> v)
    on a set of peer `node_detectors` (without threshold jitter in Phase 4).
    """
    x_sub = x_eval[:max_samples]
    y_sub = y_eval[:max_samples]
    node_svms = {d.node_id: d.svm_by_k[4] for d in node_detectors}

    base_t = pipeline.quantizers[4].thresholds.detach().cpu().clone()
    node_thresh: Dict[int, torch.Tensor] = {}
    for d in node_detectors:
        nid = d.node_id
        eff_jsd = float(np.mean(d.local_class_deficits)) * 0.25 + 0.025
        gen = torch.Generator(device="cpu").manual_seed(seed + 313 * (nid + 1) + 4)
        shift = torch.empty_like(base_t).uniform_(-eff_jsd, eff_jsd, generator=gen)
        t_node = (base_t * (1.0 + shift)).clamp_min(1e-5)
        for j in range(1, 3):
            t_node[j] = torch.maximum(t_node[j], t_node[j - 1] + 1e-5)
        node_thresh[nid] = t_node

    src_ids = sorted(node_svms.keys())[: min(2, len(node_svms))]
    local_evasions, cond_transfers, uncond_transfers, peer_tdrs, peer_aurocs, peer_e2es = (
        [],
        [],
        [],
        [],
        [],
        [],
    )
    batch_sz = 64

    for sid in src_ids:
        adv_batches, norm_batches = [], []
        for i in range(0, x_sub.size(0), batch_sz):
            bx = x_sub[i : i + batch_sz]
            by = y_sub[i : i + batch_sz]
            adv_b, n_b = bpda_pgd_attack_single_detector(
                pipeline=pipeline,
                svm=node_svms[sid],
                images_norm=bx,
                true_labels=by,
                dataset=dataset,
                k=4,
                eps=eps,
                tau=10.0,
                num_steps=pgd_steps,
                quant_thresholds_override=node_thresh[sid],
                seed=seed + i + sid,
            )
            adv_batches.append(adv_b.cpu())
            norm_batches.append(n_b.cpu())

        x_adv_u = torch.cat(adv_batches, dim=0)
        mean_norm = float(torch.cat(norm_batches, dim=0).mean().item())

        rep = evaluate_cross_node_transferability(
            pipeline=pipeline,
            source_node_id=sid,
            node_svms=node_svms,
            node_thresholds=node_thresh,
            x_clean=x_sub,
            x_adv_from_source=x_adv_u,
            y_true=y_sub,
            mean_norm=mean_norm,
            k=4,
        )
        local_evasions.append(rep["local_whitebox_metrics"]["adaptive_evasion_success_rate_pct"])
        cond_transfers.append(rep["conditional_cross_node_transfer_rate_pct"])
        uncond_transfers.append(rep["unconditional_cross_node_evasion_rate_pct"])
        peer_tdrs.append(rep["mean_peer_victim_metrics"]["tdr_at_5pct_fpr_pct"])
        peer_aurocs.append(rep["mean_peer_victim_metrics"]["auroc"])
        peer_e2es.append(rep["mean_peer_victim_metrics"]["end_to_end_robust_accuracy_pct"])

    return {
        "mean_local_whitebox_evasion_rate_pct": round(float(np.mean(local_evasions)), 2),
        "mean_conditional_cross_node_transfer_rate_pct": round(float(np.mean(cond_transfers)), 2),
        "mean_unconditional_cross_node_evasion_rate_pct": round(float(np.mean(uncond_transfers)), 2),
        "mean_victim_peer_tdr_at_5pct_fpr_pct": round(float(np.mean(peer_tdrs)), 2),
        "mean_victim_peer_auroc": round(float(np.mean(peer_aurocs)), 4),
        "mean_victim_peer_e2e_robust_accuracy_pct": round(float(np.mean(peer_e2es)), 2),
    }


def run_phase4_benchmark(
    dataset: str,
    arch: str,
    data_dir: str = "./data",
    phase1_dir: str = "./checkpoints/phase1",
    phase2_dir: str = "./checkpoints/phase2",
    midpoint_dir: str = "./checkpoints/midpoint",
    output_dir: str = "./checkpoints/phase4",
    tau_r: float = 0.25,
    target_centralized_frr: float = 0.0722,
    max_eval_samples: int = 1000,
    pgd_steps: int = 60,
    seed: int = 42,
) -> Dict:
    """Runs the complete Week 5 & Week 6 Phase 4 benchmark suite."""
    set_global_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tag = f"{arch.lower()}_{dataset.lower()}"

    p1_ckpt = Path(phase1_dir) / f"{tag}_phase1.pt"
    p2_json = Path(phase2_dir) / f"{tag}_phase2_metrics.json"
    mp_json = Path(midpoint_dir) / f"{tag}_midpoint_metrics.json"
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"[Phase 4] Loading Phase 1 backbone {p1_ckpt} on {device} "
        f"(centralized reference FRR={target_centralized_frr*100:.2f}%)..."
    )
    start_t = time.time()
    pipeline, _ = load_phase1_pipeline(p1_ckpt, arch=arch, tau_r=tau_r, device=device)

    _, calib_loader, test_loader = build_dataloaders(
        dataset=dataset, data_dir=data_dir, batch_size=128, num_workers=4, download=True
    )

    print(f"[Phase 4] Extracting continuous & quantized ReLU calibration pool for {tag}...")
    pool = extract_full_calib_pool(
        pipeline=pipeline,
        calib_loader=calib_loader,
        dataset=dataset,
        max_clean_pool=25000,
        max_adv_pool=4000,
    )

    x_val, y_val, x_eval, y_eval = split_val_and_test_from_loader(
        test_loader, val_samples=1500, eval_samples=max_eval_samples
    )
    val_out = inspect_tensor_dataset(pipeline, x_val, batch_size=128, include_phi=True)
    clean_eval_out = inspect_tensor_dataset(pipeline, x_eval, batch_size=128, include_phi=True)

    print(f"[Phase 4] Crafting Type I (FGSM 8/255, DeepFool l_2) test perturbations...")
    fgsm_batches, fgsm_norms = [], []
    for i in range(0, x_eval.size(0), 128):
        b_img = x_eval[i : i + 128].to(device)
        b_tgt = y_eval[i : i + 128].to(device)
        adv_b, n_b = fgsm_linf_attack(
            pipeline.model, b_img, b_tgt, dataset=dataset, eps=8.0 / 255.0
        )
        fgsm_batches.append(adv_b.cpu())
        fgsm_norms.append(n_b.cpu())
    x_fgsm = torch.cat(fgsm_batches, dim=0)
    fgsm_out = inspect_tensor_dataset(pipeline, x_fgsm, batch_size=128, include_phi=True)

    df_batches, df_norms = [], []
    for i in range(0, x_eval.size(0), 64):
        b_img = x_eval[i : i + 64].to(device)
        adv_b, n_b = deepfool_l2_attack(
            pipeline.model, b_img, dataset=dataset, num_classes=10, max_iter=40
        )
        df_batches.append(adv_b.cpu())
        df_norms.append(n_b.cpu())
    x_df = torch.cat(df_batches, dim=0)
    df_out = inspect_tensor_dataset(pipeline, x_df, batch_size=128, include_phi=True)

    attack_eval_outs = {
        "fgsm_linf_8by255": (fgsm_out, float(torch.cat(fgsm_norms, dim=0).mean().item())),
        "deepfool_l2": (df_out, float(torch.cat(df_norms, dim=0).mean().item())),
    }

    # =========================================================================
    # 1. Five-System Comparison & Medoid Ablation (m_med in {1, 5, 10}) at N=20, alpha=0.1
    # =========================================================================
    print(f"[Phase 4] Running 5-System Comparison & Medoid Ablation (N=20, alpha=0.1, Clique)...")
    medoid_ablation_results: Dict[str, Dict] = {}
    reference_n20_mmed5_detectors: List[SwarmNodeDetector] = []

    for m_med in (1, 5, 10):
        m_key = f"m_med_{m_med}" if m_med > 1 else "centroid_only_m_med_1"
        res_m, dets_m, _ = run_gossip_swarm_experiment(
            num_nodes=20,
            alpha=0.1,
            regime="A",
            topology="clique",
            p_conn=1.0,
            e_gossip=5,
            m_med=m_med,
            pool=pool,
            val_out=val_out,
            y_val=y_val,
            clean_eval_out=clean_eval_out,
            y_eval=y_eval,
            attack_eval_outs=attack_eval_outs,
            tau_r=tau_r,
            target_centralized_frr=target_centralized_frr,
            max_evaluated_nodes=8,
            seed=seed,
        )
        t2_trans = evaluate_type2_transfer_on_detectors(
            pipeline=pipeline,
            node_detectors=dets_m,
            x_eval=x_eval,
            y_eval=y_eval,
            dataset=dataset,
            eps=8.0 / 255.0,
            pgd_steps=pgd_steps,
            seed=seed + m_med,
        )
        res_m["type2_local_cross_node_transfer_Q4_eps8"] = t2_trans
        medoid_ablation_results[m_key] = res_m

        if m_med == 5:
            reference_n20_mmed5_detectors = dets_m

        q4_m = res_m["Q_4"]
        bw_q4 = res_m["bandwidth_by_k"]["Q_4"]["p2p_bandwidth_kb_per_node_per_round"]
        print(
            f"  -> {m_key}: Clean FRR={q4_m['mean_isolated_clean_frr_pct']:.2f}% | "
            f"Eff. Clean Acc={q4_m['mean_effective_clean_accuracy_pct']:.2f}% | "
            f"Bandwidth={bw_q4:.2f} KB/round | "
            f"Type II Transfer={t2_trans['mean_conditional_cross_node_transfer_rate_pct']:.2f}% "
            f"(Victim TDR@5%FPR={t2_trans['mean_victim_peer_tdr_at_5pct_fpr_pct']:.2f}%)"
        )

    # Continuous Mahalanobis Gossip Baseline (equalized target_frr)
    print(f"[Phase 4] Evaluating Continuous Mahalanobis Gossip Baseline (Lee et al., 2018)...")
    corr_pool_mask = pool["preds_clean"].eq(pool["y_clean"])
    val_corr_mask = val_out["preds"].eq(y_val)
    maha = ContinuousMahalanobisDetector(
        num_classes=10, feat_dim=pipeline.penultimate_dim
    )
    maha.fit_gossiped_gaussian(
        phi_clean=pool["phi_clean"][corr_pool_mask],
        y_clean=pool["y_clean"][corr_pool_mask],
        val_phi=val_out["phi"][val_corr_mask],
        val_ratios=val_out["ratios"][val_corr_mask],
        tau_r=tau_r,
        target_frr=target_centralized_frr,
    )
    maha_eval = maha.evaluate(
        clean_phi=clean_eval_out["phi"],
        clean_preds=clean_eval_out["preds"],
        clean_ratios=clean_eval_out["ratios"],
        y_eval=y_eval,
        attack_outs=attack_eval_outs,
    )
    maha_pkt_kb = maha.packet_size_bytes() / 1024.0
    maha_eval["packet_size_kb"] = round(maha_pkt_kb, 2)
    maha_eval["p2p_bandwidth_kb_per_node_per_round"] = round(maha_pkt_kb, 2)
    maha_eval["p2p_bandwidth_kb_per_node_per_round_clique20"] = round(19.0 * maha_pkt_kb, 2)

    central_ref = json.loads(p2_json.read_text(encoding="utf-8")) if p2_json.exists() else {}
    midpoint_ref = json.loads(mp_json.read_text(encoding="utf-8")) if mp_json.exists() else {}

    # =========================================================================
    # 2. Week 5: Regime A vs. Regime B Scaling Sweeps Across N in {5, 10, 20, 50}
    # =========================================================================
    scale_regime_results: Dict[str, Dict] = {}
    for regime in ("A", "B"):
        scale_regime_results[f"Regime_{regime}"] = {}
        for n_nodes in (5, 10, 20, 50):
            print(
                f"[Phase 4 - Wk 5] Scaling Sweep: Regime={regime}, N={n_nodes}, alpha=0.1, m_med=5..."
            )
            res_n, _, _ = run_gossip_swarm_experiment(
                num_nodes=n_nodes,
                alpha=0.1,
                regime=regime,
                topology="erdos_renyi",
                p_conn=0.5,
                e_gossip=5,
                m_med=5,
                pool=pool,
                val_out=val_out,
                y_val=y_val,
                clean_eval_out=clean_eval_out,
                y_eval=y_eval,
                attack_eval_outs=attack_eval_outs,
                tau_r=tau_r,
                target_centralized_frr=target_centralized_frr,
                max_evaluated_nodes=min(n_nodes, 6),
                seed=seed + n_nodes,
            )
            scale_regime_results[f"Regime_{regime}"][f"N_{n_nodes}"] = res_n

    # =========================================================================
    # 3. Week 6: P2P Communication Ablations (E_gossip, Topology, and Dirichlet alpha)
    # =========================================================================
    egossip_ablation: Dict[str, Dict] = {}
    for e_gos in (1, 5, 10, 20):
        print(
            f"[Phase 4 - Wk 6] Gossip Frequency Ablation: E_gossip={e_gos} epochs (N=20, Ring, alpha=0.1)..."
        )
        res_eg, _, _ = run_gossip_swarm_experiment(
            num_nodes=20,
            alpha=0.1,
            regime="A",
            topology="ring",
            p_conn=1.0,
            e_gossip=e_gos,
            m_med=5,
            pool=pool,
            val_out=val_out,
            y_val=y_val,
            clean_eval_out=clean_eval_out,
            y_eval=y_eval,
            attack_eval_outs=attack_eval_outs,
            tau_r=tau_r,
            target_centralized_frr=target_centralized_frr,
            max_evaluated_nodes=6,
            seed=seed + e_gos,
        )
        egossip_ablation[f"E_gossip_{e_gos}"] = res_eg

    topology_ablation: Dict[str, Dict] = {}
    topo_configs = [
        ("clique", "clique", 1.0),
        ("ring_d2", "ring", 1.0),
        ("erdos_renyi_p0.2", "erdos_renyi", 0.2),
        ("erdos_renyi_p0.5", "erdos_renyi", 0.5),
        ("erdos_renyi_p1.0", "erdos_renyi", 1.0),
    ]
    for topo_key, topo_type, p_val in topo_configs:
        print(
            f"[Phase 4 - Wk 6] Topology Ablation: {topo_key} (N=20, alpha=0.1, E_gossip=10)..."
        )
        res_tp, _, _ = run_gossip_swarm_experiment(
            num_nodes=20,
            alpha=0.1,
            regime="A",
            topology=topo_type,
            p_conn=p_val,
            e_gossip=10,
            m_med=5,
            pool=pool,
            val_out=val_out,
            y_val=y_val,
            clean_eval_out=clean_eval_out,
            y_eval=y_eval,
            attack_eval_outs=attack_eval_outs,
            tau_r=tau_r,
            target_centralized_frr=target_centralized_frr,
            max_evaluated_nodes=6,
            seed=seed + 7,
        )
        topology_ablation[topo_key] = res_tp

    alpha_gossip_sweep: Dict[str, Dict] = {}
    for alpha_val in [0.05, 0.1, 0.5, 1.0, float("inf")]:
        a_key = "inf_iid" if np.isinf(alpha_val) else f"alpha_{alpha_val}"
        print(f"[Phase 4] Non-IID Alpha Sweep with Summary Gossip: {a_key} (N=20, m_med=5)...")
        res_a, _, _ = run_gossip_swarm_experiment(
            num_nodes=20,
            alpha=alpha_val,
            regime="A",
            topology="clique",
            p_conn=1.0,
            e_gossip=5,
            m_med=5,
            pool=pool,
            val_out=val_out,
            y_val=y_val,
            clean_eval_out=clean_eval_out,
            y_eval=y_eval,
            attack_eval_outs=attack_eval_outs,
            tau_r=tau_r,
            target_centralized_frr=target_centralized_frr,
            max_evaluated_nodes=6,
            seed=seed,
        )
        alpha_gossip_sweep[a_key] = res_a

    elapsed_min = (time.time() - start_t) / 60.0

    phase4_ckpt_path = out_dir / f"{tag}_phase4_gossip.pt"
    torch.save(
        {
            "tag": tag,
            "arch": arch,
            "dataset": dataset,
            "tau_r": tau_r,
            "target_centralized_frr": target_centralized_frr,
            "phase1_checkpoint": str(p1_ckpt),
            "quantizer_thresholds": {
                k: q.thresholds.cpu() for k, q in pipeline.quantizers.items()
            },
            "reference_n20_alpha01_mmed5_nodes": [
                {
                    "node_id": d.node_id,
                    "part_stats": {
                        "num_samples": d.part_stats.num_samples,
                        "class_counts": d.part_stats.class_counts,
                        "jsd_to_uniform": d.part_stats.jsd_to_uniform,
                        "num_missing_or_starved_classes": d.part_stats.num_missing_or_starved_classes,
                    },
                    "local_class_deficits": d.local_class_deficits.tolist(),
                    "svm_state_by_k": {
                        k: svm.export_state() for k, svm in d.svm_by_k.items()
                    },
                }
                for d in reference_n20_mmed5_detectors
            ],
        },
        phase4_ckpt_path,
    )

    summary = {
        "tag": tag,
        "arch": arch,
        "dataset": dataset,
        "tau_r": tau_r,
        "centralized_reference_frr_pct": round(target_centralized_frr * 100.0, 2),
        "runtime_minutes": round(elapsed_min, 2),
        "five_system_and_medoid_comparison_N20_alpha01": {
            "centralized_safetynet_phase2_ref": central_ref.get("type1_benchmark", {}).get("Q_4", {}),
            "isolated_non_iid_swarm_midpoint_ref": midpoint_ref.get("alpha_sweep_N20_RegimeA", {})
            .get("alpha_0.1", {})
            .get("Q_4", {}),
            "continuous_mahalanobis_gossip": maha_eval,
            "swarm_safetynet_medoid_ablation": medoid_ablation_results,
        },
        "week5_scaling_regimes_AB_N5_10_20_50": scale_regime_results,
        "week6_egossip_frequency_ablation_ring": egossip_ablation,
        "week6_topology_ablation": topology_ablation,
        "alpha_skew_sweep_with_gossip": alpha_gossip_sweep,
        "phase4_checkpoint": str(phase4_ckpt_path),
    }

    json_path = out_dir / f"{tag}_phase4_metrics.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    m5_q4 = medoid_ablation_results["m_med_5"]["Q_4"]
    m10_q4 = medoid_ablation_results["m_med_10"]["Q_4"]
    m5_bw = medoid_ablation_results["m_med_5"]["bandwidth_by_k"]["Q_4"][
        "p2p_bandwidth_kb_per_node_per_round"
    ]
    print(
        f"[Phase 4 Complete] {tag} (N=20, alpha=0.1):\n"
        f"  Continuous Mahalanobis Gossip -> Clean FRR: {maha_eval['clean_frr_pct']:.2f}% | "
        f"Bandwidth: {maha_eval['p2p_bandwidth_kb_per_node_per_round']:.1f} KB/round\n"
        f"  Swarm-SafetyNet (m_med=5)     -> Clean FRR: {m5_q4['mean_isolated_clean_frr_pct']:.2f}% | "
        f"Eff. Clean Acc: {m5_q4['mean_effective_clean_accuracy_pct']:.2f}% | "
        f"Bandwidth: {m5_bw:.2f} KB/round\n"
        f"  Swarm-SafetyNet (m_med=10)    -> Clean FRR: {m10_q4['mean_isolated_clean_frr_pct']:.2f}% | "
        f"Eff. Clean Acc: {m10_q4['mean_effective_clean_accuracy_pct']:.2f}%\n"
        f"  Saved checkpoint to {phase4_ckpt_path} and metrics to {json_path}."
    )

    pipeline.close()
    return summary


def run_phase4_selftest() -> Dict:
    """Deterministic Phase 4 unit self-test."""
    set_global_seed(42)
    rng = np.random.default_rng(42)

    bw_comparison = {}
    for arch_name, m_dim in [("resnet20_m64", 64), ("vgg16_bn_m512", 512)]:
        q_dummy = rng.integers(0, 4, size=(400, m_dim)).astype(np.float32)
        y_dummy = rng.integers(0, 10, size=(400,)).astype(np.int64)

        pkt_m5 = extract_node_gossip_packet(
            node_id=0, q_clean_node=q_dummy, y_clean_node=y_dummy, k=4, m_med=5
        )
        assert len(pkt_m5.classes) == 10
        for c_entry in pkt_m5.classes.values():
            assert c_entry.centroid.shape == (m_dim,)
            assert c_entry.medoids.shape == (5, m_dim)
            assert c_entry.variance_bitmask.shape == (m_dim,)

        pkt_m10 = extract_node_gossip_packet(
            node_id=0, q_clean_node=q_dummy, y_clean_node=y_dummy, k=4, m_med=10
        )
        maha = ContinuousMahalanobisDetector(num_classes=10, feat_dim=m_dim)
        safetynet_m5_kb = pkt_m5.payload_bytes() / 1024.0
        safetynet_m10_kb = pkt_m10.payload_bytes() / 1024.0
        maha_kb = maha.packet_size_bytes() / 1024.0
        assert safetynet_m5_kb < 8.0, (
            f"Swarm-SafetyNet (m_med=5) bandwidth must be < 8 KB/round, got {safetynet_m5_kb}"
        )
        assert safetynet_m10_kb < 15.0, (
            f"Swarm-SafetyNet (m_med=10) bandwidth must be < 15 KB/round, got {safetynet_m10_kb}"
        )
        bw_comparison[arch_name] = {
            "mmed5_kb_per_round": round(safetynet_m5_kb, 3),
            "mmed10_kb_per_round": round(safetynet_m10_kb, 3),
            "mahalanobis_kb_per_round": round(maha_kb, 2),
            "bandwidth_reduction_factor_vs_maha": round(maha_kb / max(1e-6, safetynet_m5_kb), 1),
        }

    ring20 = P2PTopologyGraph(num_nodes=20, topology="ring", seed=42)
    dummy_packets = {
        i: NodeGossipPacket(node_id=i, k=4, num_features_m=64, m_med=5, classes={})
        for i in range(20)
    }
    peers_reached_by_egossip = {}
    for e_gos in (20, 10, 5, 1):
        _, bw_info = exchange_prototypes_over_p2p(
            dummy_packets, ring20, e_gossip=e_gos, total_local_epochs=20
        )
        peers_reached_by_egossip[f"E_gossip_{e_gos}"] = bw_info["mean_distinct_peers_reached"]

    assert (
        peers_reached_by_egossip["E_gossip_20"]
        < peers_reached_by_egossip["E_gossip_10"]
        < peers_reached_by_egossip["E_gossip_5"]
        < peers_reached_by_egossip["E_gossip_1"]
    )
    assert peers_reached_by_egossip["E_gossip_1"] == 19.0

    res = {
        "bandwidth_comparison_mmed5": bw_comparison,
        "ring20_peers_reached_by_egossip": peers_reached_by_egossip,
    }
    print("[Phase 4 Self-Test] All assertions passed successfully:")
    print(json.dumps(res, indent=2))
    return res


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Swarm-SafetyNet Phase 4: Quantized Summary & Medoid Gossip Benchmark"
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="evaluate",
        choices=["evaluate", "selftest"],
        help="'evaluate' runs Phase 4 summary gossip sweeps; 'selftest' runs unit checks.",
    )
    parser.add_argument("--dataset", type=str, default="cifar10", choices=["cifar10", "svhn"])
    parser.add_argument("--arch", type=str, default="resnet20", choices=["resnet20", "vgg16_bn"])
    parser.add_argument("--data-dir", type=str, default="./data")
    parser.add_argument("--phase1-dir", type=str, default="./checkpoints/phase1")
    parser.add_argument("--phase2-dir", type=str, default="./checkpoints/phase2")
    parser.add_argument("--midpoint-dir", type=str, default="./checkpoints/midpoint")
    parser.add_argument("--output-dir", type=str, default="./checkpoints/phase4")
    parser.add_argument("--tau-r", type=float, default=0.25)
    parser.add_argument(
        "--target-frr",
        type=float,
        default=0.0722,
        help="Centralized IID reference FRR (0.0722 on CIFAR-10, 0.0650 on SVHN).",
    )
    parser.add_argument("--max-eval-samples", type=int, default=1000)
    parser.add_argument("--pgd-steps", type=int, default=60)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.mode == "selftest":
        run_phase4_selftest()
        return

    run_phase4_benchmark(
        dataset=args.dataset,
        arch=args.arch,
        data_dir=args.data_dir,
        phase1_dir=args.phase1_dir,
        phase2_dir=args.phase2_dir,
        midpoint_dir=args.midpoint_dir,
        output_dir=args.output_dir,
        tau_r=args.tau_r,
        target_centralized_frr=args.target_frr,
        max_eval_samples=args.max_eval_samples,
        pgd_steps=args.pgd_steps,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()