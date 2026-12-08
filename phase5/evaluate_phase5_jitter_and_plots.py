#!/usr/bin/env python3
"""
phase5/evaluate_phase5_jitter_and_plots.py — Phase 5 Threshold-Jitter Hardening & Report Compiler
=================================================================================================
Course: CSCI 6960 — Security and Privacy in Machine Learning (Fall 2026)
Author: Lorenzo Carta (cartal@rpi.edu, RCS ID: cartal)

Executes Week 7 (Phase 5) deliverables:
1. Threshold-Jitter Defense Sweeps Against Cross-Node Type II Transferability:
   - Sweeps relative per-node threshold jitter sigma_t in {0.0, 0.02, 0.05, 0.08, 0.12, 0.20}
     across Swarm-SafetyNet peers loaded from Phase 4 (N=20, alpha=0.1, m_med=5) for Q_4.
   - At each sigma_t, every peer (both compromised source node u and victim peers v != u)
     applies its own privately jittered quantization thresholds t^{(i)} and calibrates its
     RBF-SVM to the same target Clean FRR as centralized SafetyNet.
   - Evaluates Clean FRR (%), Effective Clean Accuracy (%), Conditional & Unconditional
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
from torch.utils.data import DataLoader

from datasets import build_dataloaders, set_global_seed
from models import build_backbone
from safetynet_core import SafetyNetFeaturePipeline
from safetynet_svm import PerClassRBFSVM
from attacks_type2_bpda import bpda_pgd_attack_single_detector
from threshold_jitter_defense import (
    clone_and_adapt_svm_for_jitter,
    compile_phase5_figures_and_tables,
    evaluate_jittered_cross_node_transfer,
    generate_jittered_node_thresholds,
)


def _log(msg: str) -> None:
    print(msg, flush=True)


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
    Executes the Phase 5 Threshold-Jitter Hardening evaluation across
    sigma_t in {0.00, 0.02, 0.05, 0.08, 0.12, 0.20}.
    """
    set_global_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tag = f"{arch.lower()}_{dataset.lower()}"

    p1_ckpt = Path(phase1_dir) / f"{tag}_phase1.pt"
    p4_ckpt = Path(phase4_dir) / f"{tag}_phase4_gossip.pt"
    mp_ckpt = Path(midpoint_dir) / f"{tag}_midpoint_swarm.pt"
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    _log(
        f"[Phase 5] Loading Phase 1 & Phase 4 Swarm-SafetyNet checkpoints for {tag} on {device}..."
    )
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

    _log(f"[Phase 5] Extracting validation features ({x_val.size(0)} samples)...")
    val_raw = extract_raw_phi_preds_ratios(pipeline, x_val, batch_size=128)
    val_corr_mask = val_raw["preds"].eq(y_val)
    val_phi_corr = val_raw["phi"][val_corr_mask]
    val_preds_corr = val_raw["preds"][val_corr_mask]
    val_ratios_corr = val_raw["ratios"][val_corr_mask]

    all_node_ids = sorted(base_svms_by_k[4].keys())
    num_nodes = len(all_node_ids)
    source_nodes = all_node_ids[: min(num_source_nodes, num_nodes)]
    base_thresh_q4 = pipeline.quantizers[4].thresholds.detach().cpu().clone()

    pgd_batch_size = 64 if arch.lower().startswith("vgg") else 128

    sigma_grid = [0.00, 0.02, 0.05, 0.08, 0.12, 0.20]
    jitter_sweep_eps8: Dict[str, Dict] = {}
    jitter_sweep_eps4: Dict[str, Dict] = {}

    for s_idx, sigma_t in enumerate(sigma_grid, start=1):
        s_key = f"sigma_{sigma_t:.2f}"
        step_t0 = time.time()
        _log(
            f"[Phase 5] [{s_idx}/{len(sigma_grid)}] sigma_t={sigma_t:.2f} ({tag}, "
            f"target_frr={base_target_frr*100:.2f}%, {len(source_nodes)} sources, T={pgd_steps})..."
        )

        jittered_thresh_map = generate_jittered_node_thresholds(
            base_thresh_q4,
            num_nodes=max(all_node_ids) + 1,
            sigma_t=sigma_t,
            seed=seed + 700,
        )
        jittered_svms: Dict[int, PerClassRBFSVM] = {}
        for nid in all_node_ids:
            t_nid = jittered_thresh_map[nid]
            q_val_nid = (val_phi_corr.unsqueeze(1) >= t_nid.unsqueeze(0)).float().sum(dim=1)
            jittered_svms[nid] = clone_and_adapt_svm_for_jitter(
                base_svms_by_k[4][nid],
                sigma_t=sigma_t,
                val_q_clean_jittered=q_val_nid,
                val_preds_clean=val_preds_corr,
                val_ratios_clean=val_ratios_corr,
                base_target_frr=base_target_frr,
            )

        for eps_int, eps_val, target_dict in [
            (8, 8.0 / 255.0, jitter_sweep_eps8),
            (4, 4.0 / 255.0, jitter_sweep_eps4),
        ]:
            src_reports = []
            for sid in source_nodes:
                src_thresh_u = jittered_thresh_map[sid]
                src_svm_u = jittered_svms[sid]

                adv_l, norm_l = [], []
                for i in range(0, x_eval.size(0), pgd_batch_size):
                    bx = x_eval[i : i + pgd_batch_size]
                    by = y_eval[i : i + pgd_batch_size]
                    adv_b, n_b = bpda_pgd_attack_single_detector(
                        pipeline=pipeline,
                        svm=src_svm_u,
                        images_norm=bx,
                        true_labels=by,
                        dataset=dataset,
                        k=4,
                        eps=eps_val,
                        tau=10.0,
                        num_steps=pgd_steps,
                        quant_thresholds_override=src_thresh_u,
                        seed=seed + sid + i,
                    )
                    adv_l.append(adv_b.cpu())
                    norm_l.append(n_b.cpu())

                x_adv_u = torch.cat(adv_l, dim=0)
                norm_u = float(torch.cat(norm_l, dim=0).mean().item())

                rep = evaluate_jittered_cross_node_transfer(
                    pipeline=pipeline,
                    source_node_id=sid,
                    source_svm=src_svm_u,
                    source_thresholds=src_thresh_u,
                    victim_svms=jittered_svms,
                    victim_thresholds=jittered_thresh_map,
                    x_clean=x_eval,
                    x_adv_from_source=x_adv_u,
                    y_true=y_eval,
                    mean_norm=norm_u,
                    sigma_t=sigma_t,
                    k=4,
                )
                src_reports.append(rep)

            v_frrs = [r["mean_peer_victim_metrics"]["clean_frr_pct"] for r in src_reports]
            v_eff_accs = [
                r["mean_peer_victim_metrics"]["effective_clean_accuracy_pct"]
                for r in src_reports
            ]
            v_tdrs = [
                r["mean_peer_victim_metrics"]["tdr_at_5pct_fpr_pct"] for r in src_reports
            ]
            v_aurocs = [r["mean_peer_victim_metrics"]["auroc"] for r in src_reports]
            v_e2es = [
                r["mean_peer_victim_metrics"]["end_to_end_robust_accuracy_pct"]
                for r in src_reports
            ]
            cond_trans = [
                r["conditional_cross_node_transfer_rate_pct"] for r in src_reports
            ]
            uncond_trans = [
                r["unconditional_cross_node_evasion_rate_pct"] for r in src_reports
            ]
            code_mismatch = [r["mean_cross_node_code_mismatch_l1"] for r in src_reports]

            target_dict[s_key] = {
                "sigma_t": sigma_t,
                "mean_victim_clean_frr_pct": round(float(np.mean(v_frrs)), 2),
                "mean_victim_effective_clean_accuracy_pct": round(float(np.mean(v_eff_accs)), 2),
                "mean_conditional_cross_node_transfer_rate_pct": round(float(np.mean(cond_trans)), 2),
                "std_conditional_cross_node_transfer_rate_pct": round(float(np.std(cond_trans)), 2),
                "mean_unconditional_cross_node_evasion_rate_pct": round(float(np.mean(uncond_trans)), 2),
                "mean_victim_peer_tdr_at_5pct_fpr_pct": round(float(np.mean(v_tdrs)), 2),
                "mean_victim_peer_auroc": round(float(np.mean(v_aurocs)), 4),
                "mean_victim_peer_e2e_robust_accuracy_pct": round(float(np.mean(v_e2es)), 2),
                "mean_cross_node_code_mismatch_l1": round(float(np.mean(code_mismatch)), 4),
                "per_source_breakdown": src_reports,
            }

        e8 = jitter_sweep_eps8[s_key]
        e4 = jitter_sweep_eps4[s_key]
        _log(
            f"  -> Done sigma_t={sigma_t:.2f} in {time.time() - step_t0:.1f}s | "
            f"eps=8/255: FRR={e8['mean_victim_clean_frr_pct']:.2f}%, "
            f"Transfer={e8['mean_conditional_cross_node_transfer_rate_pct']:.2f}%, "
            f"TDR@5%={e8['mean_victim_peer_tdr_at_5pct_fpr_pct']:.2f}%, "
            f"AUROC={e8['mean_victim_peer_auroc']:.4f} | "
            f"eps=4/255: Transfer={e4['mean_conditional_cross_node_transfer_rate_pct']:.2f}%, "
            f"AUROC={e4['mean_victim_peer_auroc']:.4f}"
        )

    elapsed_min = (time.time() - start_t) / 60.0

    summary = {
        "tag": tag,
        "arch": arch,
        "dataset": dataset,
        "num_evaluated_nodes": num_nodes,
        "num_source_nodes": len(source_nodes),
        "target_frr_pct": round(base_target_frr * 100.0, 2),
        "pgd_steps_T": pgd_steps,
        "eval_samples": int(x_eval.size(0)),
        "runtime_minutes": round(elapsed_min, 2),
        "threshold_jitter_sweep_Q4_eps8": jitter_sweep_eps8,
        "threshold_jitter_sweep_Q4_eps4": jitter_sweep_eps4,
    }

    ckpt_out = out_dir / f"{tag}_phase5_jitter.pt"
    torch.save(summary, ckpt_out)
    json_out = out_dir / f"{tag}_phase5_metrics.json"
    with open(json_out, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    pipeline.close()
    _log(f"[Phase 5] Saved checkpoint to {ckpt_out} and metrics to {json_out} ({elapsed_min:.2f} min).")
    return summary


def run_phase5_selftest() -> Dict:
    """Deterministic Phase 5 self-test verifying threshold jitter monotonicity."""
    set_global_seed(42)
    base_t = torch.tensor([[0.35], [0.75], [1.25]], dtype=torch.float32).repeat(1, 64)

    for sigma_t in (0.0, 0.02, 0.05, 0.08, 0.12, 0.20):
        t_map = generate_jittered_node_thresholds(base_t, num_nodes=10, sigma_t=sigma_t, seed=42)
        assert len(t_map) == 10
        for _, t_mat in t_map.items():
            assert t_mat.shape == (3, 64)
            assert torch.all(t_mat[0] > 0.0)
            assert torch.all(t_mat[1] > t_mat[0])
            assert torch.all(t_mat[2] > t_mat[1])

    res = {
        "threshold_jitter_monotonicity_verified_for_sigma": [0.0, 0.02, 0.05, 0.08, 0.12, 0.20],
        "num_nodes_tested": 10,
    }
    _log("[Phase 5 Self-Test] All assertions passed successfully:")
    _log(json.dumps(res, indent=2))
    return res


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Swarm-SafetyNet Phase 5: Threshold-Jitter Hardening & Report Plot/Table Compiler"
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="evaluate",
        choices=["evaluate", "compile_report_assets", "selftest"],
        help="'evaluate' runs jitter sweeps; 'compile_report_assets' builds plots/tables; 'selftest' runs unit checks.",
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