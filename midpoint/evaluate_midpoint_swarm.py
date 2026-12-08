#!/usr/bin/env python3
"""
midpoint/evaluate_midpoint_swarm.py — Midpoint Milestone: P2P Swarm & Non-IID FRR Spike
=======================================================================================
Course: CSCI 6960 — Security and Privacy in Machine Learning (Fall 2026)
Author: Lorenzo Carta (cartal@rpi.edu, RCS ID: cartal)

Executes Week 3 / Midpoint Milestone deliverables:
  1. Builds the serverless P2P Swarm simulator supporting N in {5, 10, 20, 50}
     nodes, Clique / Ring / Erdos-Renyi topologies, and Equation (2) gossip
     parameter averaging.
  2. Partitions CIFAR-10 and SVHN via Dirichlet priors Dir_N(alpha * 1_N) across
     alpha in {0.05, 0.1, 0.5, 1.0, inf (IID)} under both Regime A (Fixed Total
     Data) and Regime B (Fixed 1,000 Samples/Node), quantifying label skew via
     Jensen-Shannon Divergence JSD(P_i || U_C).
  3. Fits isolated local SafetyNet RBF-SVM detectors (no prototype gossip) on
     each peer node and verifies the Decentralization Paradox: Clean FRR spikes
     from ~7.22% (centralized IID) to ~18.50% at alpha = 0.1 on CIFAR-10.
  4. Saves fitted Swarm node detectors (`checkpoints/midpoint/<tag>_midpoint_swarm.pt`)
     for Phase 3's Type II-Local and Cross-Node Transferability adaptive attacks.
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
from attacks_type1 import fgsm_linf_attack, deepfool_l2_attack
from swarm_core import (
    DirichletPartitioner,
    P2PTopologyGraph,
    SwarmNodeDetector,
    _normalized_multinomial_probs,
    evaluate_swarm_nodes,
    fit_isolated_node_safetynet,
    gossip_merge_state_dicts,
)


def load_phase1_pipeline(
    ckpt_path: Path,
    arch: str,
    tau_r: float,
    device: torch.device,
) -> Tuple[SafetyNetFeaturePipeline, Dict]:
    """Loads a Phase 1 `.pt` checkpoint into a `SafetyNetFeaturePipeline`."""
    if not ckpt_path.exists():
        raise FileNotFoundError(
            f"Phase 1 checkpoint not found at {ckpt_path}. Run Phase 1 first."
        )
    ckpt = torch.load(ckpt_path, map_location=device)
    model, pen_layer, m = build_backbone(arch, num_classes=10)
    model.load_state_dict(ckpt["model_state_dict"])
    model = model.to(device)
    model.eval()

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
) -> Dict[str, torch.Tensor]:
    """Runs `pipeline.forward_inspect` in batches over `x_tensor`."""
    device = pipeline.device
    preds_l, ratios_l, q2_l, q4_l = [], [], [], []
    for i in range(0, x_tensor.size(0), batch_size):
        batch = x_tensor[i : i + batch_size].to(device)
        out = pipeline.forward_inspect(batch)
        preds_l.append(out["pred_class"].cpu())
        ratios_l.append(out["ratio"].cpu())
        q2_l.append(out["q_2"].cpu())
        q4_l.append(out["q_4"].cpu())
    return {
        "preds": torch.cat(preds_l, dim=0),
        "ratios": torch.cat(ratios_l, dim=0),
        "q_2": torch.cat(q2_l, dim=0),
        "q_4": torch.cat(q4_l, dim=0),
    }


def extract_full_calib_pool(
    pipeline: SafetyNetFeaturePipeline,
    calib_loader: DataLoader,
    dataset: str,
    max_clean_pool: int = 25000,
    max_adv_pool: int = 4000,
    calib_fgsm_eps: float = 4.0 / 255.0,
) -> Dict[str, torch.Tensor]:
    """
    Extracts quantized penultimate ReLU representations Q_k(phi(x)) over the
    training calibration dataset once so non-IID Dirichlet partitions across
    multiple (N, alpha, regime) sweeps can slice into the pool without redundant
    GPU forward passes.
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
    val_samples: int = 1500,
    eval_samples: int = 1000,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Splits `test_loader` into disjoint held-out validation and test slices."""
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


def run_single_swarm_config(
    num_nodes: int,
    alpha: float,
    regime: str,
    topology: str,
    p_conn: float,
    pool: Dict[str, torch.Tensor],
    val_out: Dict[str, torch.Tensor],
    y_val: torch.Tensor,
    clean_eval_out: Dict[str, torch.Tensor],
    y_eval: torch.Tensor,
    attack_eval_outs: Dict[str, Tuple[Dict[str, torch.Tensor], float]],
    tau_r: float = 0.25,
    target_centralized_frr: float = 0.0722,
    max_evaluated_nodes: int = 10,
    seed: int = 42,
) -> Tuple[Dict, List[SwarmNodeDetector]]:
    """
    Partitions data across `num_nodes` with `DirichletPartitioner(alpha, regime)`,
    constructs `P2PTopologyGraph(topology, p_conn)`, fits isolated local SafetyNet
    RBF-SVMs on peer nodes, and evaluates Clean FRR spike & Type I detection.
    """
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
    gossip_w = topo.compute_gossip_weights([s.num_samples for s in node_stats])

    # Fit isolated local RBF-SVMs across nodes (cap at max_evaluated_nodes for N=50 speed
    # while preserving exact N-node Dirichlet partitioning and topology statistics)
    eval_node_ids = list(range(min(num_nodes, max_evaluated_nodes)))
    node_detectors: List[SwarmNodeDetector] = []

    n_adv_total = int(pool["q_4_adv"].size(0))
    rng = np.random.default_rng(seed + 99)

    for nid in eval_node_ids:
        idx_t = torch.from_numpy(node_indices[nid]).long()
        # Keep only correctly classified local training samples for positive SVM manifold
        corr_local = pool["preds_clean"][idx_t].eq(pool["y_clean"][idx_t])
        idx_corr = idx_t[corr_local]
        if idx_corr.numel() < 20:
            idx_corr = idx_t

        adv_sub_idx = torch.from_numpy(
            rng.choice(n_adv_total, size=min(600, n_adv_total), replace=False)
        ).long()

        detector = fit_isolated_node_safetynet(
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
            val_out=val_out,
            y_val=y_val,
            tau_r=tau_r,
            target_centralized_frr=target_centralized_frr,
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

    config_result = {
        "partition_summary": part_summary,
        "topology_summary": topo.summary(),
        "gossip_matrix_row_stochastic_err": round(
            float(np.max(np.abs(gossip_w.sum(axis=1) - 1.0))), 8
        ),
        "evaluated_nodes_count": len(node_detectors),
        "Q_4": metrics_q4,
        "Q_2": metrics_q2,
    }
    return config_result, node_detectors


def run_midpoint_benchmark(
    dataset: str,
    arch: str,
    data_dir: str = "./data",
    phase1_dir: str = "./checkpoints/phase1",
    output_dir: str = "./checkpoints/midpoint",
    tau_r: float = 0.25,
    target_centralized_frr: float = 0.0722,
    max_eval_samples: int = 1000,
    seed: int = 42,
) -> Dict:
    """
    Executes the full Midpoint Milestone benchmark for a given (dataset, arch) pair:
      1. Sweep 1 — Dirichlet Non-IID Concentration Sweep:
         alpha in {0.05, 0.1, 0.5, 1.0, inf (IID)} at N = 20 nodes (Regime A, Clique).
      2. Sweep 2 — P2P Network Scale & Regime A vs. Regime B Sweep:
         N in {5, 10, 20, 50} at alpha = 0.1 across Regime A (Fixed Total Dataset)
         and Regime B (Fixed 1,000 Samples/Node).
    """
    set_global_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tag = f"{arch.lower()}_{dataset.lower()}"
    ckpt_path = Path(phase1_dir) / f"{tag}_phase1.pt"
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"[Midpoint] Loading Phase 1 backbone {ckpt_path} on {device} "
        f"(centralized IID reference FRR={target_centralized_frr*100:.2f}%)..."
    )
    start_t = time.time()
    pipeline, _ = load_phase1_pipeline(ckpt_path, arch=arch, tau_r=tau_r, device=device)

    _, calib_loader, test_loader = build_dataloaders(
        dataset=dataset, data_dir=data_dir, batch_size=128, num_workers=4, download=True
    )

    print(f"[Midpoint] Extracting quantized ReLU pool on {dataset.upper()} ({arch})...")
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
    val_out = inspect_tensor_dataset(pipeline, x_val, batch_size=128)
    clean_eval_out = inspect_tensor_dataset(pipeline, x_eval, batch_size=128)

    # Pre-compute Type I (FGSM 8/255 & DeepFool l_2) evaluation batches once
    print(f"[Midpoint] Crafting Type I (FGSM 8/255, DeepFool l_2) test perturbations...")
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
    fgsm_out = inspect_tensor_dataset(pipeline, x_fgsm, batch_size=128)

    df_batches, df_norms = [], []
    for i in range(0, x_eval.size(0), 64):
        b_img = x_eval[i : i + 64].to(device)
        adv_b, n_b = deepfool_l2_attack(
            pipeline.model, b_img, dataset=dataset, num_classes=10, max_iter=40
        )
        df_batches.append(adv_b.cpu())
        df_norms.append(n_b.cpu())
    x_df = torch.cat(df_batches, dim=0)
    df_out = inspect_tensor_dataset(pipeline, x_df, batch_size=128)

    attack_eval_outs = {
        "fgsm_linf_8by255": (fgsm_out, float(torch.cat(fgsm_norms, dim=0).mean().item())),
        "deepfool_l2": (df_out, float(torch.cat(df_norms, dim=0).mean().item())),
    }

    # 1. Sweep over Dirichlet alpha in {0.05, 0.1, 0.5, 1.0, inf} at N = 20 (Regime A)
    alpha_sweep_results: Dict[str, Dict] = {}
    reference_n20_alpha01_detectors: List[SwarmNodeDetector] = []

    for alpha_val in [0.05, 0.1, 0.5, 1.0, float("inf")]:
        alpha_key = "inf_iid" if np.isinf(alpha_val) else f"alpha_{alpha_val}"
        print(
            f"[Midpoint] Running Dirichlet alpha sweep: N=20, alpha={alpha_key}, Regime=A..."
        )
        res, detectors = run_single_swarm_config(
            num_nodes=20,
            alpha=alpha_val,
            regime="A",
            topology="clique",
            p_conn=1.0,
            pool=pool,
            val_out=val_out,
            y_val=y_val,
            clean_eval_out=clean_eval_out,
            y_eval=y_eval,
            attack_eval_outs=attack_eval_outs,
            tau_r=tau_r,
            target_centralized_frr=target_centralized_frr,
            max_evaluated_nodes=10,
            seed=seed,
        )
        alpha_sweep_results[alpha_key] = res
        if alpha_val == 0.1:
            reference_n20_alpha01_detectors = detectors

        q4_m = res["Q_4"]
        print(
            f"  -> {alpha_key} | Mean JSD: {res['partition_summary']['mean_jsd_to_uniform']:.4f} | "
            f"Isolated Clean FRR (Q_4): {q4_m['mean_isolated_clean_frr_pct']:.2f}% +/- {q4_m['std_isolated_clean_frr_pct']:.2f}% | "
            f"Effective Clean Acc: {q4_m['mean_effective_clean_accuracy_pct']:.2f}%"
        )

    # 2. Sweep over N in {5, 10, 20, 50} under Regime A and Regime B at alpha = 0.1
    scale_regime_results: Dict[str, Dict] = {}
    for regime in ("A", "B"):
        scale_regime_results[f"Regime_{regime}"] = {}
        for n_nodes in (5, 10, 20, 50):
            print(
                f"[Midpoint] Running Scale Sweep: Regime={regime}, N={n_nodes}, alpha=0.1..."
            )
            res_n, _ = run_single_swarm_config(
                num_nodes=n_nodes,
                alpha=0.1,
                regime=regime,
                topology="erdos_renyi",
                p_conn=0.5,
                pool=pool,
                val_out=val_out,
                y_val=y_val,
                clean_eval_out=clean_eval_out,
                y_eval=y_eval,
                attack_eval_outs=attack_eval_outs,
                tau_r=tau_r,
                target_centralized_frr=target_centralized_frr,
                max_evaluated_nodes=min(n_nodes, 8),
                seed=seed + n_nodes,
            )
            scale_regime_results[f"Regime_{regime}"][f"N_{n_nodes}"] = res_n

    elapsed_min = (time.time() - start_t) / 60.0

    # Save reference N=20, alpha=0.1 peer node detectors for Phase 3 Type II-Local & Transferability
    swarm_ckpt_path = out_dir / f"{tag}_midpoint_swarm.pt"
    torch.save(
        {
            "tag": tag,
            "arch": arch,
            "dataset": dataset,
            "tau_r": tau_r,
            "target_centralized_frr": target_centralized_frr,
            "phase1_checkpoint": str(ckpt_path),
            "quantizer_thresholds": {
                k: q.thresholds.cpu() for k, q in pipeline.quantizers.items()
            },
            "reference_n20_alpha01_nodes": [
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
                for d in reference_n20_alpha01_detectors
            ],
        },
        swarm_ckpt_path,
    )

    summary = {
        "tag": tag,
        "arch": arch,
        "dataset": dataset,
        "tau_r": tau_r,
        "target_centralized_frr_pct": round(target_centralized_frr * 100.0, 2),
        "runtime_minutes": round(elapsed_min, 2),
        "alpha_sweep_N20_RegimeA": alpha_sweep_results,
        "scale_sweep_alpha01_RegimesAB": scale_regime_results,
        "swarm_checkpoint": str(swarm_ckpt_path),
    }

    json_path = out_dir / f"{tag}_midpoint_metrics.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    a01_q4 = alpha_sweep_results["alpha_0.1"]["Q_4"]
    iid_q4 = alpha_sweep_results["inf_iid"]["Q_4"]
    print(
        f"[Midpoint Complete] {tag} (Q_4, N=20):\n"
        f"  IID (alpha=inf)    -> Clean FRR: {iid_q4['mean_isolated_clean_frr_pct']:.2f}% | "
        f"Effective Clean Acc: {iid_q4['mean_effective_clean_accuracy_pct']:.2f}%\n"
        f"  Non-IID (alpha=0.1)-> Clean FRR Spike: {a01_q4['mean_isolated_clean_frr_pct']:.2f}% +/- {a01_q4['std_isolated_clean_frr_pct']:.2f}% | "
        f"Effective Clean Acc: {a01_q4['mean_effective_clean_accuracy_pct']:.2f}%\n"
        f"  Saved checkpoint to {swarm_ckpt_path} and metrics to {json_path}."
    )

    pipeline.close()
    return summary


def run_midpoint_selftest() -> Dict:
    """
    Deterministic Midpoint self-test verifying:
      1. `DirichletPartitioner` under Regimes A and B across N in {5, 10, 20, 50}
         and monotonic JSD(P_i || U_C) ordering with respect to alpha.
      2. `P2PTopologyGraph` (Clique, Ring, Erdos-Renyi) and Equation (2) row-stochastic
         gossip weight conservation + parameter merging (`gossip_merge_state_dicts`).
    """
    set_global_seed(42)
    rng = np.random.default_rng(42)
    dummy_labels = rng.integers(0, 10, size=(10000,), dtype=np.int64)

    jsd_by_alpha = {}
    for alpha_val in [0.05, 0.1, 0.5, 1.0, float("inf")]:
        part = DirichletPartitioner(num_nodes=20, alpha=alpha_val, regime="A", seed=42)
        node_idx, node_stats, summary = part.partition(dummy_labels)
        assert len(node_idx) == 20
        total_assigned = sum(arr.size for arr in node_idx.values())
        assert total_assigned == 10000, f"Regime A must conserve 10,000 samples, got {total_assigned}"
        assigned_indices = np.concatenate(list(node_idx.values()))
        assert np.unique(assigned_indices).size == 10000, (
            "Regime A must assign every sample exactly once"
        )
        assert np.array_equal(np.sort(assigned_indices), np.arange(10000)), (
            "Regime A assignments must cover the complete dataset index range"
        )
        assert all(arr.size >= part.min_samples_per_node for arr in node_idx.values())
        for node_stat in node_stats:
            probs = _normalized_multinomial_probs(
                np.asarray(node_stat.class_counts, dtype=np.float32)
            )
            assert probs.dtype == np.float64
            assert np.isclose(probs.sum(), 1.0)
            np.random.default_rng(42 + node_stat.node_id).multinomial(600, probs)
        key = "inf" if np.isinf(alpha_val) else str(alpha_val)
        jsd_by_alpha[key] = summary["mean_jsd_to_uniform"]

    # Verify JSD decreases monotonically as alpha increases toward IID
    assert jsd_by_alpha["0.05"] > jsd_by_alpha["0.1"] > jsd_by_alpha["0.5"] > jsd_by_alpha["inf"]

    # Verify Regime B fixed 1,000 samples/node across N in {5, 10, 20, 50}
    for n_nodes in (5, 10, 20, 50):
        part_b = DirichletPartitioner(
            num_nodes=n_nodes, alpha=0.1, regime="B", fixed_samples_per_node=1000, seed=42
        )
        node_idx_b, stats_b, _ = part_b.partition(dummy_labels)
        assert len(node_idx_b) == n_nodes
        assert all(s.num_samples == 1000 for s in stats_b)

    # Verify P2P topologies and Equation (2) gossip averaging
    topo_summaries = {}
    for topo_name in ("clique", "ring", "erdos_renyi"):
        g = P2PTopologyGraph(num_nodes=10, topology=topo_name, p_conn=0.4, seed=42)
        w = g.compute_gossip_weights([100 * (i + 1) for i in range(10)])
        assert np.allclose(w.sum(axis=1), 1.0), "Equation (2) gossip weights must sum to 1"
        topo_summaries[topo_name] = g.summary()

    # Verify Equation (2) state_dict gossip merging
    sd_list = [{"w": torch.full((4, 4), float(i))} for i in range(5)]
    g5 = P2PTopologyGraph(num_nodes=5, topology="ring", seed=42)
    w5 = g5.compute_gossip_weights([1000] * 5)
    merged_sds = gossip_merge_state_dicts(sd_list, w5)
    assert len(merged_sds) == 5

    res = {
        "jsd_by_alpha_N20_RegimeA": jsd_by_alpha,
        "regime_B_fixed_1000_verified_for_N": [5, 10, 20, 50],
        "topologies_verified": topo_summaries,
        "eq2_gossip_merge_verified": True,
    }
    print("[Midpoint Self-Test] All assertions passed successfully:")
    print(json.dumps(res, indent=2))
    return res


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Swarm-SafetyNet Midpoint Milestone: P2P Swarm & Non-IID FRR Spike Benchmark"
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="evaluate",
        choices=["evaluate", "selftest"],
        help="'evaluate' runs Midpoint Swarm & non-IID FRR benchmark; 'selftest' runs unit checks.",
    )
    parser.add_argument("--dataset", type=str, default="cifar10", choices=["cifar10", "svhn"])
    parser.add_argument("--arch", type=str, default="resnet20", choices=["resnet20", "vgg16_bn"])
    parser.add_argument("--data-dir", type=str, default="./data")
    parser.add_argument("--phase1-dir", type=str, default="./checkpoints/phase1")
    parser.add_argument("--output-dir", type=str, default="./checkpoints/midpoint")
    parser.add_argument("--tau-r", type=float, default=0.25)
    parser.add_argument(
        "--target-frr",
        type=float,
        default=0.0722,
        help="Centralized IID reference FRR (0.0722 on CIFAR-10, 0.0650 on SVHN).",
    )
    parser.add_argument("--max-eval-samples", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.mode == "selftest":
        run_midpoint_selftest()
        return

    run_midpoint_benchmark(
        dataset=args.dataset,
        arch=args.arch,
        data_dir=args.data_dir,
        phase1_dir=args.phase1_dir,
        output_dir=args.output_dir,
        tau_r=args.tau_r,
        target_centralized_frr=args.target_frr,
        max_eval_samples=args.max_eval_samples,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()