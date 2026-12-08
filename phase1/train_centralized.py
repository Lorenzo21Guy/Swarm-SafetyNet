#!/usr/bin/env python3
"""
phase1/train_centralized.py — Phase-1-Only Centralized Trainer & Calibrator
===========================================================================
Course: CSCI 6960 — Security and Privacy in Machine Learning (Fall 2026)
Author: Lorenzo Carta (cartal@rpi.edu, RCS ID: cartal)

Placed in the `phase1/` subfolder because centralized from-scratch backbone
training and Phase-1 hook/quantizer smoke-testing are specific to Week 1
(Phase 1). Subsequent phases load the saved checkpoints and import `datasets.py`,
`models.py`, and `safetynet_core.py` from the project root.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, asdict
import json
import sys
import time
from pathlib import Path
from typing import Dict, Optional, Tuple, Union

# Allow importing root-level reusable modules (`datasets`, `models`, `safetynet_core`)
# whether executed as `python3 phase1/train_centralized.py` or from inside `phase1/`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from datasets import build_dataloaders, set_global_seed
from models import build_backbone
from safetynet_core import SafetyNetFeaturePipeline


@dataclass
class Phase1Config:
    """Configuration for Phase 1 centralized backbone training & calibration."""
    dataset: str = "cifar10"          # Choices: {"cifar10", "svhn"}
    arch: str = "resnet20"            # Choices: {"resnet20", "vgg16_bn"}
    data_dir: str = "./data"
    output_dir: str = "./checkpoints/phase1"
    epochs: int = 100
    batch_size: int = 128
    lr: float = 0.1
    momentum: float = 0.9
    weight_decay: float = 1e-4
    num_workers: int = 4
    seed: int = 42
    tau_r: float = 0.25
    quant_levels: Tuple[int, ...] = (2, 4)
    positive_only_quantiles: bool = True
    max_calib_samples: int = 20000
    amp: bool = True
    device: str = "cuda" if torch.cuda.is_available() else "cpu"


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    scaler: Optional[torch.cuda.amp.GradScaler] = None,
) -> Tuple[float, float]:
    """Runs one epoch of centralized SGD training."""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    use_amp = scaler is not None and device.type == "cuda"

    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)

        if use_amp:
            with torch.cuda.amp.autocast():
                logits = model(images)
                loss = F.cross_entropy(logits, targets)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            logits = model(images)
            loss = F.cross_entropy(logits, targets)
            loss.backward()
            optimizer.step()

        batch_sz = int(targets.size(0))
        running_loss += float(loss.item()) * batch_sz
        preds = logits.argmax(dim=-1)
        correct += int(preds.eq(targets).sum().item())
        total += batch_sz

    return running_loss / max(1, total), 100.0 * correct / max(1, total)


@torch.no_grad()
def evaluate_phase1_pipeline(
    pipeline: SafetyNetFeaturePipeline,
    loader: DataLoader,
) -> Dict[str, Union[float, Dict[str, float]]]:
    """
    Evaluates Clean Test Accuracy, Ratio Gate Rejection Rate (at tau_R=0.25),
    Accuracy on Gate-Accepted Samples, and Quantized Activation Code Statistics.
    """
    pipeline.model.eval()
    total = 0
    correct_all = 0
    flagged_all = 0
    flagged_among_correct = 0
    flagged_among_incorrect = 0
    correct_among_accepted = 0
    accepted_total = 0
    ratio_sum = 0.0

    level_histograms: Dict[int, torch.Tensor] = {
        k: torch.zeros(k, dtype=torch.long) for k in pipeline.quantizers
    }

    for images, targets in loader:
        targets = targets.to(pipeline.device, non_blocking=True)
        out = pipeline.forward_inspect(images)
        preds = out["pred_class"]
        flagged = out["flagged_boundary"]
        accepted = out["passed_gate"]
        ratio = out["ratio"]

        is_correct = preds.eq(targets)
        batch_sz = int(targets.size(0))
        total += batch_sz
        correct_all += int(is_correct.sum().item())
        flagged_all += int(flagged.sum().item())
        flagged_among_correct += int((flagged & is_correct).sum().item())
        flagged_among_incorrect += int((flagged & (~is_correct)).sum().item())
        accepted_total += int(accepted.sum().item())
        correct_among_accepted += int((accepted & is_correct).sum().item())
        ratio_sum += float(ratio.sum().item())

        for k in pipeline.quantizers:
            q_k = out[f"q_{k}"].long().cpu()
            for lvl in range(k):
                level_histograms[k][lvl] += int((q_k == lvl).sum().item())

    quant_distributions: Dict[str, Dict[str, float]] = {}
    for k, hist in level_histograms.items():
        total_codes = max(1, int(hist.sum().item()))
        quant_distributions[f"Q_{k}"] = {
            f"level_{lvl}_pct": round(100.0 * int(hist[lvl].item()) / total_codes, 2)
            for lvl in range(k)
        }

    return {
        "clean_test_accuracy_pct": round(100.0 * correct_all / max(1, total), 2),
        "gate_accepted_accuracy_pct": round(
            100.0 * correct_among_accepted / max(1, accepted_total), 2
        ),
        "ratio_gate_overall_flag_rate_pct": round(100.0 * flagged_all / max(1, total), 2),
        "ratio_gate_clean_frr_on_correct_pct": round(
            100.0 * flagged_among_correct / max(1, correct_all), 2
        ),
        "ratio_gate_catch_rate_on_misclassified_pct": round(
            100.0 * flagged_among_incorrect / max(1, total - correct_all), 2
        ),
        "mean_top2_confidence_ratio": round(ratio_sum / max(1, total), 4),
        "quantized_code_occupancy": quant_distributions,
    }


def run_phase1_training_and_calibration(cfg: Phase1Config) -> Dict:
    """Trains centralized backbone, calibrates Q_k thresholds, and saves checkpoint."""
    set_global_seed(cfg.seed)
    device = torch.device(cfg.device)
    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_loader, calib_loader, test_loader = build_dataloaders(
        dataset=cfg.dataset,
        data_dir=cfg.data_dir,
        batch_size=cfg.batch_size,
        num_workers=cfg.num_workers,
        download=True,
    )

    model, penultimate_layer, penultimate_dim = build_backbone(cfg.arch, num_classes=10)
    model = model.to(device)

    wd = (
        5e-4
        if cfg.arch.lower().startswith("vgg") and cfg.weight_decay == 1e-4
        else cfg.weight_decay
    )
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=cfg.lr,
        momentum=cfg.momentum,
        weight_decay=wd,
        nesterov=True,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, cfg.epochs)
    )
    scaler = torch.cuda.amp.GradScaler() if (cfg.amp and device.type == "cuda") else None

    print(
        f"[Phase 1] Training centralized {cfg.arch} (m={penultimate_dim}) on {cfg.dataset.upper()} "
        f"for {cfg.epochs} epochs on {device}..."
    )
    start_time = time.time()

    for epoch in range(1, cfg.epochs + 1):
        train_loss, train_acc = train_one_epoch(
            model, train_loader, optimizer, device, scaler
        )
        scheduler.step()
        if epoch % 10 == 0 or epoch == cfg.epochs:
            print(
                f"  Epoch [{epoch:03d}/{cfg.epochs:03d}] | "
                f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}% | "
                f"LR: {scheduler.get_last_lr()[0]:.5f}"
            )

    elapsed_min = (time.time() - start_time) / 60.0

    pipeline = SafetyNetFeaturePipeline(
        model=model,
        penultimate_layer=penultimate_layer,
        penultimate_dim=penultimate_dim,
        tau_r=cfg.tau_r,
        quant_levels=cfg.quant_levels,
        per_channel=True,
        positive_only=cfg.positive_only_quantiles,
        device=device,
    )

    calib_stats = pipeline.calibrate_from_loader(
        calib_loader, max_samples=cfg.max_calib_samples
    )
    eval_stats = evaluate_phase1_pipeline(pipeline, test_loader)

    tag = f"{cfg.arch.lower()}_{cfg.dataset.lower()}"
    ckpt_path = out_dir / f"{tag}_phase1.pt"
    torch.save(
        {
            "config": asdict(cfg),
            "arch": cfg.arch,
            "dataset": cfg.dataset,
            "penultimate_dim": penultimate_dim,
            "model_state_dict": model.state_dict(),
            "tau_r": cfg.tau_r,
            "quantizer_thresholds": {
                k: q.thresholds.cpu() for k, q in pipeline.quantizers.items()
            },
            "calibration_stats": calib_stats,
            "evaluation_stats": eval_stats,
        },
        ckpt_path,
    )

    summary = {
        "tag": tag,
        "arch": cfg.arch,
        "dataset": cfg.dataset,
        "penultimate_dim_m": penultimate_dim,
        "tau_r": cfg.tau_r,
        "quant_levels_k": list(cfg.quant_levels),
        "training_minutes": round(elapsed_min, 2),
        "calibration": calib_stats,
        "test_evaluation": eval_stats,
        "checkpoint_path": str(ckpt_path),
    }

    json_path = out_dir / f"{tag}_phase1_metrics.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    pipeline.close()
    print(f"[Phase 1] Saved checkpoint to {ckpt_path} and metrics to {json_path}.")
    return summary


def run_phase1_selftest() -> Dict:
    """
    Deterministic smoke & unit verification test over synthetic 32x32 batches
    for both ResNet-20 (m=64) and VGG-16-BN (m=512).
    """
    set_global_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    results = {}

    for arch, expected_m in [("resnet20", 64), ("vgg16_bn", 512)]:
        model, pen_layer, m = build_backbone(arch, num_classes=10)
        assert m == expected_m, f"Expected m={expected_m} for {arch}, got {m}"

        pipeline = SafetyNetFeaturePipeline(
            model=model,
            penultimate_layer=pen_layer,
            penultimate_dim=m,
            tau_r=0.25,
            quant_levels=(2, 4),
            per_channel=True,
            positive_only=True,
            device=device,
        )

        x_calib = torch.randn(64, 3, 32, 32, device=device)
        with torch.no_grad():
            _ = model(x_calib)
            phi_calib = pipeline.extractor.features

        assert phi_calib.shape == (64, expected_m)
        assert torch.all(phi_calib >= 0)

        for k, quantizer in pipeline.quantizers.items():
            t_mat = quantizer.fit_quantiles(phi_calib)
            assert t_mat.shape == (k - 1, expected_m)
            assert torch.all(t_mat[0] > 0)
            for j in range(1, k - 1):
                assert torch.all(t_mat[j] > t_mat[j - 1])

        x_test = torch.randn(16, 3, 32, 32, device=device)
        out = pipeline.forward_inspect(x_test)

        for k in (2, 4):
            q_k = out[f"q_{k}"]
            assert q_k.shape == (16, expected_m)
            unique_vals = set(torch.unique(q_k).cpu().long().tolist())
            assert unique_vals.issubset(set(range(k)))

        ratio = out["ratio"]
        assert ratio.shape == (16,)
        assert torch.all((ratio >= 0.0) & (ratio <= 1.0))

        results[arch] = {
            "penultimate_dim_m": expected_m,
            "phi_non_negative": bool(torch.all(phi_calib >= 0).item()),
            "q2_unique_levels": sorted(torch.unique(out["q_2"]).cpu().long().tolist()),
            "q4_unique_levels": sorted(torch.unique(out["q_4"]).cpu().long().tolist()),
            "mean_ratio_R": round(float(ratio.mean().item()), 4),
            "flagged_count_at_tau_0.25": int(out["flagged_boundary"].sum().item()),
        }
        pipeline.close()

    print("[Phase 1 Self-Test] All assertions passed successfully:")
    print(json.dumps(results, indent=2))
    return results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Swarm-SafetyNet Phase 1 Trainer & Quantile Calibrator"
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="train",
        choices=["train", "selftest"],
        help="'train' runs centralized backbone training & calibration; 'selftest' runs unit checks.",
    )
    parser.add_argument("--dataset", type=str, default="cifar10", choices=["cifar10", "svhn"])
    parser.add_argument("--arch", type=str, default="resnet20", choices=["resnet20", "vgg16_bn"])
    parser.add_argument("--data-dir", type=str, default="./data")
    parser.add_argument("--output-dir", type=str, default="./checkpoints/phase1")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=0.1)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--tau-r", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-amp", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.mode == "selftest":
        run_phase1_selftest()
        return

    cfg = Phase1Config(
        dataset=args.dataset,
        arch=args.arch,
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        tau_r=args.tau_r,
        seed=args.seed,
        amp=not args.no_amp,
    )
    run_phase1_training_and_calibration(cfg)


if __name__ == "__main__":
    main()