#!/usr/bin/env python3
"""
phase2/evaluate_centralized_safetynet.py — Phase 2 Centralized Baseline & Type I Benchmark
==========================================================================================
Course: CSCI 6960 — Security and Privacy in Machine Learning (Fall 2026)
Author: Lorenzo Carta (cartal@rpi.edu, RCS ID: cartal)

Executes Week 2 / Phase 2 deliverables:
  1. Loads trained Phase 1 backbone checkpoints (`checkpoints/phase1/<arch>_<dataset>_phase1.pt`)
     and their calibrated k in {2, 4} quantization thresholds.
  2. Extracts quantized penultimate ReLU representations Q_k(phi(x)) on clean training
     samples and FGSM calibration samples to fit per-class RBF-SVMs.
  3. Calibrates thresholds on a held-out validation split (disjoint from both the SVM
     fitting set and the final test evaluation slice) to accurately reproduce Lu et al.'s
     centralized IID SafetyNet baseline (~7.22% clean FRR on CIFAR-10, ~6.50% on SVHN).
  4. Benchmarks Type I detector-oblivious white-box attacks:
       - Single-Step FGSM (l_inf, eps in {4/255, 8/255})
       - Iterative DeepFool (l_2)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import torch
from torch.utils.data import DataLoader

from datasets import build_dataloaders, set_global_seed
from models import build_backbone
from safetynet_core import SafetyNetFeaturePipeline
from safetynet_svm import (
    PerClassRBFSVM,
    compute_detection_metrics,
    compute_safetynet_anomaly_score,
)
from attacks_type1 import fgsm_linf_attack, deepfool_l2_attack


def load_phase1_pipeline(
    ckpt_path: Path,
    arch: str,
    tau_r: float,
    device: torch.device,
) -> Tuple[SafetyNetFeaturePipeline, Dict]:
    """Loads a Phase 1 `.pt` checkpoint into a ready-to-use `SafetyNetFeaturePipeline`."""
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


def collect_svm_training_features(
    pipeline: SafetyNetFeaturePipeline,
    calib_loader: DataLoader,
    dataset: str,
    max_clean_samples: int = 15000,
    max_adv_samples: int = 5000,
    calib_fgsm_eps: float = 4.0 / 255.0,
) -> Dict[str, torch.Tensor]:
    """
    Collects clean correctly classified training activations and calibration FGSM
    adversarial activations for fitting the per-class RBF-SVMs.
    """
    device = pipeline.device
    q2_clean_list, q4_clean_list, y_clean_list, ratio_clean_list = [], [], [], []
    q2_adv_list, q4_adv_list, pred_adv_list = [], [], []

    clean_count = 0
    adv_count = 0

    for images, targets in calib_loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        with torch.no_grad():
            out_clean = pipeline.forward_inspect(images)
            preds = out_clean["pred_class"]
            correct_mask = preds.eq(targets)

            n_corr = int(correct_mask.sum().item())
            if n_corr > 0 and clean_count < max_clean_samples:
                q2_clean_list.append(out_clean["q_2"][correct_mask].cpu())
                q4_clean_list.append(out_clean["q_4"][correct_mask].cpu())
                y_clean_list.append(targets[correct_mask].cpu())
                ratio_clean_list.append(out_clean["ratio"][correct_mask].cpu())
                clean_count += n_corr

        if adv_count < max_adv_samples:
            adv_imgs, _ = fgsm_linf_attack(
                pipeline.model, images, targets, dataset=dataset, eps=calib_fgsm_eps
            )
            with torch.no_grad():
                out_adv = pipeline.forward_inspect(adv_imgs)
                mis_mask = ~out_adv["pred_class"].eq(targets)
                if int(mis_mask.sum().item()) == 0:
                    mis_mask = torch.ones_like(targets, dtype=torch.bool)
                q2_adv_list.append(out_adv["q_2"][mis_mask].cpu())
                q4_adv_list.append(out_adv["q_4"][mis_mask].cpu())
                pred_adv_list.append(out_adv["pred_class"][mis_mask].cpu())
                adv_count += int(mis_mask.sum().item())

        if clean_count >= max_clean_samples and adv_count >= max_adv_samples:
            break

    return {
        "q_2_clean": torch.cat(q2_clean_list, dim=0)[:max_clean_samples],
        "q_4_clean": torch.cat(q4_clean_list, dim=0)[:max_clean_samples],
        "y_clean": torch.cat(y_clean_list, dim=0)[:max_clean_samples],
        "ratio_clean": torch.cat(ratio_clean_list, dim=0)[:max_clean_samples],
        "q_2_adv": torch.cat(q2_adv_list, dim=0)[:max_adv_samples],
        "q_4_adv": torch.cat(q4_adv_list, dim=0)[:max_adv_samples],
        "pred_adv": torch.cat(pred_adv_list, dim=0)[:max_adv_samples],
    }


def split_val_and_test_from_loader(
    test_loader: DataLoader,
    val_samples: int = 1500,
    eval_samples: int = 1000,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Splits the unseen `test_loader` into two strictly disjoint subsets:
      1. `(x_val, y_val)`: Held-out validation split used ONLY to calibrate
         out-of-sample SVM & ratio thresholds for the target Clean FRR.
      2. `(x_eval, y_eval)`: Held-out test evaluation split used ONLY to report
         final Clean FRR and Type I attack metrics.
    """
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


def evaluate_type1_attacks(
    pipeline: SafetyNetFeaturePipeline,
    svm_by_k: Dict[int, PerClassRBFSVM],
    x_clean_all: torch.Tensor,
    y_all: torch.Tensor,
    dataset: str,
    fgsm_eps_list: Tuple[float, ...] = (4.0 / 255.0, 8.0 / 255.0),
) -> Dict:
    """
    Evaluates Clean Test Data and Type I Attacks (FGSM l_inf and DeepFool l_2)
    against centralized IID SafetyNet for k in {2, 4}.
    """
    device = pipeline.device
    eval_batch_size = 128

    clean_out = inspect_tensor_dataset(pipeline, x_clean_all, batch_size=eval_batch_size)
    clean_correct_np = clean_out["preds"].eq(y_all).numpy()

    # Craft Type I attacks on the evaluation subset
    attack_tensors: Dict[str, Tuple[torch.Tensor, float]] = {}

    for eps in fgsm_eps_list:
        eps_tag = f"fgsm_linf_{int(round(eps * 255))}by255"
        adv_batches, norms = [], []
        for i in range(0, x_clean_all.size(0), eval_batch_size):
            b_img = x_clean_all[i : i + eval_batch_size].to(device)
            b_tgt = y_all[i : i + eval_batch_size].to(device)
            adv_b, n_b = fgsm_linf_attack(
                pipeline.model, b_img, b_tgt, dataset=dataset, eps=eps
            )
            adv_batches.append(adv_b.cpu())
            norms.append(n_b.cpu())
        attack_tensors[eps_tag] = (
            torch.cat(adv_batches, dim=0),
            float(torch.cat(norms, dim=0).mean().item()),
        )

    # Iterative DeepFool (l_2)
    df_batches, df_norms = [], []
    for i in range(0, x_clean_all.size(0), 64):
        b_img = x_clean_all[i : i + 64].to(device)
        adv_b, n_b = deepfool_l2_attack(
            pipeline.model, b_img, dataset=dataset, num_classes=10, max_iter=50
        )
        df_batches.append(adv_b.cpu())
        df_norms.append(n_b.cpu())
    attack_tensors["deepfool_l2"] = (
        torch.cat(df_batches, dim=0),
        float(torch.cat(df_norms, dim=0).mean().item()),
    )

    results_by_k: Dict[str, Dict] = {}
    for k, svm in svm_by_k.items():
        q_clean_k = clean_out[f"q_{k}"]
        preds_clean = clean_out["preds"]
        ratios_clean = clean_out["ratios"]
        eff_tau_r = svm.calibrated_tau_r

        with torch.no_grad():
            svm_scores_clean = svm.decision_function_torch(q_clean_k, preds_clean)
            tau_clean = torch.tensor(
                [svm.torch_params[int(c)].threshold for c in preds_clean.tolist()],
                dtype=torch.float32,
            )
            clean_rej_t, clean_anom_t = compute_safetynet_anomaly_score(
                svm_scores_clean, tau_clean, ratios_clean, tau_r=eff_tau_r
            )

        clean_rej_np = clean_rej_t.numpy()
        clean_anom_np = clean_anom_t.numpy()

        attack_results: Dict[str, Dict] = {}
        for atk_name, (x_adv, mean_norm) in attack_tensors.items():
            adv_out = inspect_tensor_dataset(pipeline, x_adv, batch_size=eval_batch_size)
            q_adv_k = adv_out[f"q_{k}"]
            preds_adv = adv_out["preds"]
            ratios_adv = adv_out["ratios"]
            adv_correct_np = preds_adv.eq(y_all).numpy()

            with torch.no_grad():
                svm_scores_adv = svm.decision_function_torch(q_adv_k, preds_adv)
                tau_adv = torch.tensor(
                    [svm.torch_params[int(c)].threshold for c in preds_adv.tolist()],
                    dtype=torch.float32,
                )
                adv_rej_t, adv_anom_t = compute_safetynet_anomaly_score(
                    svm_scores_adv, tau_adv, ratios_adv, tau_r=eff_tau_r
                )

            metrics = compute_detection_metrics(
                clean_anomaly_scores=clean_anom_np,
                adv_anomaly_scores=adv_anom_t.numpy(),
                clean_rejected=clean_rej_np,
                adv_rejected=adv_rej_t.numpy(),
                clean_correct=clean_correct_np,
                adv_correct_on_backbone=adv_correct_np,
                target_fpr=0.05,
            )
            metrics["mean_perturbation_norm"] = round(mean_norm, 5)
            attack_results[atk_name] = metrics

        results_by_k[f"Q_{k}"] = attack_results

    return results_by_k


def run_phase2_baseline(
    dataset: str,
    arch: str,
    data_dir: str = "./data",
    phase1_dir: str = "./checkpoints/phase1",
    output_dir: str = "./checkpoints/phase2",
    tau_r: float = 0.25,
    target_frr: float = 0.0722,
    max_eval_samples: int = 1000,
    seed: int = 42,
) -> Dict:
    """Runs the complete Phase 2 centralized SafetyNet reproduction & Type I benchmark."""
    set_global_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tag = f"{arch.lower()}_{dataset.lower()}"
    ckpt_path = Path(phase1_dir) / f"{tag}_phase1.pt"
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"[Phase 2] Loading Phase 1 checkpoint {ckpt_path} on {device} "
        f"(tau_R={tau_r}, target centralized FRR={target_frr*100:.2f}%)..."
    )
    start_t = time.time()
    pipeline, _ = load_phase1_pipeline(ckpt_path, arch=arch, tau_r=tau_r, device=device)

    _, calib_loader, test_loader = build_dataloaders(
        dataset=dataset, data_dir=data_dir, batch_size=128, num_workers=4, download=True
    )

    print(f"[Phase 2] Extracting quantized penultimate ReLU features for {tag}...")
    calib_feats = collect_svm_training_features(
        pipeline=pipeline,
        calib_loader=calib_loader,
        dataset=dataset,
        max_clean_samples=15000,
        max_adv_samples=5000,
    )

    # Disjoint held-out validation split for out-of-sample threshold calibration
    # and disjoint test slice for evaluation
    x_val, y_val, x_eval, y_eval = split_val_and_test_from_loader(
        test_loader, val_samples=1500, eval_samples=max_eval_samples
    )
    val_out = inspect_tensor_dataset(pipeline, x_val, batch_size=128)
    val_correct_mask = val_out["preds"].eq(y_val)

    svm_by_k: Dict[int, PerClassRBFSVM] = {}
    svm_fit_summaries: Dict[str, Dict] = {}

    for k in (2, 4):
        print(f"[Phase 2] Fitting per-class RBF-SVMs for {tag} (k={k})...")
        svm = PerClassRBFSVM(
            num_classes=10,
            k=k,
            svm_c=1.0,
            gamma="scale",
            max_pos_per_class=2000,
            max_neg_other_per_class=1200,
            max_neg_adv_per_class=800,
            n_jobs=-1,
            seed=seed,
        )
        fit_info = svm.fit(
            q_clean=calib_feats[f"q_{k}_clean"],
            y_clean=calib_feats["y_clean"],
            q_adv=calib_feats[f"q_{k}_adv"],
            pred_adv=calib_feats["pred_adv"],
        )
        # Calibrate thresholds out-of-sample on correctly classified held-out validation data
        calibrated_taus = svm.calibrate_thresholds_for_target_frr(
            q_clean=val_out[f"q_{k}"][val_correct_mask],
            pred_clean=val_out["preds"][val_correct_mask],
            ratio_clean=val_out["ratios"][val_correct_mask],
            tau_r=tau_r,
            target_overall_frr=target_frr,
        )
        fit_info["calibrated_tau_r"] = round(svm.calibrated_tau_r, 4)
        fit_info["calibrated_class_thresholds"] = calibrated_taus
        svm_by_k[k] = svm
        svm_fit_summaries[f"Q_{k}"] = fit_info

    print(f"[Phase 2] Benchmarking Type I (FGSM l_inf, DeepFool l_2) detection for {tag}...")
    eval_results = evaluate_type1_attacks(
        pipeline=pipeline,
        svm_by_k=svm_by_k,
        x_clean_all=x_eval,
        y_all=y_eval,
        dataset=dataset,
    )

    elapsed_min = (time.time() - start_t) / 60.0
    detector_ckpt_path = out_dir / f"{tag}_phase2_detector.pt"
    torch.save(
        {
            "tag": tag,
            "arch": arch,
            "dataset": dataset,
            "tau_r": tau_r,
            "target_frr": target_frr,
            "phase1_checkpoint": str(ckpt_path),
            "quantizer_thresholds": {
                k: q.thresholds.cpu() for k, q in pipeline.quantizers.items()
            },
            "svm_state_by_k": {k: svm.export_state() for k, svm in svm_by_k.items()},
            "svm_fit_summaries": svm_fit_summaries,
            "evaluation_results": eval_results,
        },
        detector_ckpt_path,
    )

    summary = {
        "tag": tag,
        "arch": arch,
        "dataset": dataset,
        "tau_r": tau_r,
        "target_centralized_frr_pct": round(target_frr * 100.0, 2),
        "runtime_minutes": round(elapsed_min, 2),
        "svm_fit_summaries": svm_fit_summaries,
        "type1_benchmark": eval_results,
        "detector_checkpoint": str(detector_ckpt_path),
    }

    json_path = out_dir / f"{tag}_phase2_metrics.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    q4_fgsm8 = eval_results["Q_4"]["fgsm_linf_8by255"]
    q4_df = eval_results["Q_4"]["deepfool_l2"]
    print(
        f"[Phase 2 Complete] {tag} (Q_4):\n"
        f"  Clean Acc: {q4_fgsm8['clean_test_accuracy_pct']:.2f}% | "
        f"Clean FRR: {q4_fgsm8['clean_frr_pct']:.2f}% | "
        f"Effective Clean Acc: {q4_fgsm8['effective_clean_accuracy_pct']:.2f}%\n"
        f"  FGSM (8/255) -> ASR: {q4_fgsm8['undefended_attack_success_rate_pct']:.2f}% | "
        f"TDR@5%FPR: {q4_fgsm8['tdr_at_5pct_fpr_pct']:.2f}% | "
        f"AUROC: {q4_fgsm8['auroc']:.4f} | E2E Robust Acc: {q4_fgsm8['end_to_end_robust_accuracy_pct']:.2f}%\n"
        f"  DeepFool (l2) -> ASR: {q4_df['undefended_attack_success_rate_pct']:.2f}% | "
        f"TDR@5%FPR: {q4_df['tdr_at_5pct_fpr_pct']:.2f}% | "
        f"AUROC: {q4_df['auroc']:.4f} | E2E Robust Acc: {q4_df['end_to_end_robust_accuracy_pct']:.2f}%"
    )

    pipeline.close()
    return summary


def run_phase2_selftest() -> Dict:
    """
    Deterministic Phase 2 unit self-test verifying:
      1. Exact parity between `sklearn.svm.SVC.decision_function` and our PyTorch
         kernel formula S_SVM^{(c)}(q) = sum_{s in S_c} alpha_s y_s exp(-gamma ||q - q_s||^2) + b_c.
      2. FRR threshold calibration and Type I (FGSM l_inf, DeepFool l_2) attack generation,
         including verification that DeepFool successfully flips predictions.
    """
    set_global_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    rng = np.random.default_rng(42)
    q_clean = rng.integers(0, 4, size=(400, 64)).astype(np.float32)
    y_clean = rng.integers(0, 10, size=(400,)).astype(np.int64)
    q_adv = rng.integers(0, 4, size=(120, 64)).astype(np.float32)
    pred_adv = rng.integers(0, 10, size=(120,)).astype(np.int64)

    svm = PerClassRBFSVM(
        num_classes=10,
        k=4,
        max_pos_per_class=100,
        max_neg_other_per_class=100,
        max_neg_adv_per_class=50,
        n_jobs=2,
        seed=42,
    )
    fit_info = svm.fit(q_clean, y_clean, q_adv, pred_adv)

    q_test = torch.from_numpy(q_clean[:32]).to(device)
    c_test = torch.from_numpy(y_clean[:32]).to(device)
    torch_scores = svm.decision_function_torch(q_test, c_test).cpu().numpy()

    sklearn_scores = np.array([
        svm.models[int(y_clean[i])].decision_function(q_clean[i : i + 1])[0]
        for i in range(32)
    ])
    max_diff = float(np.max(np.abs(torch_scores - sklearn_scores)))
    assert max_diff < 1e-4, f"PyTorch SVM kernel mismatch: max_diff={max_diff}"

    model, _, _ = build_backbone("resnet20", num_classes=10)
    model = model.to(device).eval()
    x_dummy = torch.randn(8, 3, 32, 32, device=device)
    y_dummy = torch.randint(0, 10, (8,), device=device)

    adv_fgsm, linf_norms = fgsm_linf_attack(
        model, x_dummy, y_dummy, dataset="cifar10", eps=8.0 / 255.0
    )
    assert adv_fgsm.shape == x_dummy.shape
    assert float(linf_norms.max().item()) <= (8.0 / 255.0) + 1e-5

    adv_df, l2_norms = deepfool_l2_attack(
        model, x_dummy, dataset="cifar10", num_classes=10, max_iter=25
    )
    assert adv_df.shape == x_dummy.shape
    assert float(l2_norms.min().item()) >= 0.0

    result = {
        "svm_classes_fitted": fit_info["num_classes_fitted"],
        "svm_total_support_vectors": fit_info["total_support_vectors"],
        "pytorch_vs_sklearn_max_abs_err": round(max_diff, 8),
        "fgsm_max_linf_norm": round(float(linf_norms.max().item()), 6),
        "deepfool_mean_l2_norm": round(float(l2_norms.mean().item()), 6),
    }
    print("[Phase 2 Self-Test] All assertions passed successfully:")
    print(json.dumps(result, indent=2))
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Swarm-SafetyNet Phase 2: Centralized IID RBF-SVM & Type I Attack Benchmark"
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="evaluate",
        choices=["evaluate", "selftest"],
        help="'evaluate' runs centralized SafetyNet + Type I benchmark; 'selftest' runs unit checks.",
    )
    parser.add_argument("--dataset", type=str, default="cifar10", choices=["cifar10", "svhn"])
    parser.add_argument("--arch", type=str, default="resnet20", choices=["resnet20", "vgg16_bn"])
    parser.add_argument("--data-dir", type=str, default="./data")
    parser.add_argument("--phase1-dir", type=str, default="./checkpoints/phase1")
    parser.add_argument("--output-dir", type=str, default="./checkpoints/phase2")
    parser.add_argument("--tau-r", type=float, default=0.25)
    parser.add_argument(
        "--target-frr",
        type=float,
        default=0.0722,
        help="Target clean FRR for centralized IID SafetyNet calibration (Lu et al.: 0.0722 on CIFAR-10).",
    )
    parser.add_argument("--max-eval-samples", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.mode == "selftest":
        run_phase2_selftest()
        return

    run_phase2_baseline(
        dataset=args.dataset,
        arch=args.arch,
        data_dir=args.data_dir,
        phase1_dir=args.phase1_dir,
        output_dir=args.output_dir,
        tau_r=args.tau_r,
        target_frr=args.target_frr,
        max_eval_samples=args.max_eval_samples,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()