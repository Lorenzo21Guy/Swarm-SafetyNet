#!/usr/bin/env python3
"""
safetynet_core.py — Reusable SafetyNet Hooks, Quantizer & Ratio Gate (Phases 1–5)
=================================================================================
Course: CSCI 6960 — Security and Privacy in Machine Learning (Fall 2026)
Author: Lorenzo Carta (cartal@rpi.edu, RCS ID: cartal)

Implements the core SafetyNet (Lu et al., ICCV 2017) primitives reused across
centralized baselines, P2P Swarm prototype gossip, and adaptive BPDA attacks:
1. `PenultimateReLUExtractor`: PyTorch forward hook capturing phi(x) in R_{>=0}^m.
2. `ConfidenceRatioGate`: Top-2 softmax probability ratio R(x) = p_(2)(x)/p_(1)(x) >= tau_R
   (with tau_R = 0.25).
3. `ActivationQuantizer`: k-level activation quantizer Q_k(z) = sum_{j=1}^{k-1} I(z >= t_j)
   for k in {2, 4}, calibrated via empirical quantiles 0 < t_1 < ... < t_{k-1}
   with optional per-node threshold jitter delta_t_j^{(i)} ~ U(-sigma_t, sigma_t).
4. `SafetyNetFeaturePipeline`: Unified wrapper combining f_theta, hook extractor,
   confidence ratio gate, and k in {2, 4} quantizers.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader


class PenultimateReLUExtractor:
    """
    Attaches a PyTorch forward hook to the penultimate ReLU layer of f_theta
    to capture continuous penultimate activations phi(x) in R_{>=0}^m without
    altering the forward pass or P2P backbone weight optimization.
    """

    def __init__(self, target_module: nn.Module, detach: bool = True):
        self.target_module = target_module
        self.detach = detach
        self._features: Optional[torch.Tensor] = None
        self._handle = self.target_module.register_forward_hook(self._hook_fn)

    def _hook_fn(
        self, module: nn.Module, inputs: Tuple[torch.Tensor, ...], output: torch.Tensor
    ) -> None:
        feat = output
        if feat.dim() > 2:
            feat = F.adaptive_avg_pool2d(feat, (1, 1)).flatten(1)
        feat = F.relu(feat)
        self._features = feat.detach() if self.detach else feat

    @property
    def features(self) -> torch.Tensor:
        if self._features is None:
            raise RuntimeError(
                "No penultimate ReLU activations captured yet. Run a forward pass first."
            )
        return self._features

    def clear(self) -> None:
        self._features = None

    def close(self) -> None:
        if self._handle is not None:
            self._handle.remove()
            self._handle = None

    def __enter__(self) -> "PenultimateReLUExtractor":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()


class ConfidenceRatioGate(nn.Module):
    """
    SafetyNet Component 1: Top-2 Confidence Ratio Gate (R).
    Let p_(1)(x) >= p_(2)(x) >= ... >= p_(C)(x) denote the sorted softmax
    probabilities of f_theta(x).
        R(x) = p_(2)(x) / p_(1)(x)
    Inputs with R(x) >= tau_R (where tau_R = 0.25) are flagged as low-confidence
    boundary samples.
    """

    def __init__(self, tau_r: float = 0.25):
        super().__init__()
        if not (0.0 < tau_r <= 1.0):
            raise ValueError(f"tau_r must be in (0, 1], got {tau_r}.")
        self.tau_r = float(tau_r)

    def compute_ratio(
        self, logits: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        probs = F.softmax(logits, dim=-1)
        top2_vals, _ = torch.topk(probs, k=2, dim=-1, largest=True, sorted=True)
        p1 = top2_vals[:, 0].clamp_min(1e-12)
        p2 = top2_vals[:, 1]
        ratio = p2 / p1
        return ratio, p1, p2

    def forward(self, logits: torch.Tensor) -> Dict[str, torch.Tensor]:
        ratio, p1, p2 = self.compute_ratio(logits)
        flagged = ratio >= self.tau_r
        preds = torch.argmax(logits, dim=-1)
        return {
            "ratio": ratio,
            "p1": p1,
            "p2": p2,
            "flagged_boundary": flagged,
            "passed_gate": ~flagged,
            "pred_class": preds,
        }


class ActivationQuantizer(nn.Module):
    """
    SafetyNet Component 2: k-Level Activation Quantization (Q_k).
    Discretizes continuous penultimate ReLU activations phi(x) in R_{>=0}^m
    into k-level codes Q_k(phi(x)) in {0, 1, ..., k-1}^m using empirical
    quantile thresholds 0 < t_1 < t_2 < ... < t_{k-1}:
        Q_k(z) = sum_{j=1}^{k-1} I(z >= t_j),   for k in {2, 4}.
    """

    def __init__(
        self,
        k: int = 4,
        num_features: int = 64,
        per_channel: bool = True,
        positive_only: bool = True,
    ):
        super().__init__()
        if k not in (2, 4):
            raise ValueError(f"Proposal specifies k in {{2, 4}}, got k={k}.")
        self.k = int(k)
        self.num_features = int(num_features)
        self.per_channel = bool(per_channel)
        self.positive_only = bool(positive_only)

        thresh_cols = self.num_features if self.per_channel else 1
        self.register_buffer("thresholds", torch.zeros(self.k - 1, thresh_cols))
        self.register_buffer("calibrated", torch.tensor(False, dtype=torch.bool))

    @torch.no_grad()
    def fit_quantiles(self, activations: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
        """
        Calibrates empirical quantile thresholds 0 < t_1 < ... < t_{k-1} at
        quantile levels q_j = j / k for j = 1, ..., k-1.
        """
        if activations.dim() != 2 or activations.size(1) != self.num_features:
            raise ValueError(
                f"Expected activations of shape (N, {self.num_features}), "
                f"got {tuple(activations.shape)}."
            )

        z = F.relu(activations.detach().float())
        quantile_levels = torch.tensor(
            [j / self.k for j in range(1, self.k)],
            dtype=torch.float32,
            device=z.device,
        )

        pos_all = z[z > 0]
        if pos_all.numel() >= self.k:
            global_t = torch.quantile(pos_all, quantile_levels)
        else:
            global_t = torch.linspace(eps, eps * self.k, steps=self.k - 1, device=z.device)

        if not self.per_channel:
            t_mat = global_t.unsqueeze(1)
        else:
            t_mat = torch.zeros(
                self.k - 1, self.num_features, dtype=torch.float32, device=z.device
            )
            for col in range(self.num_features):
                col_vals = z[:, col]
                if self.positive_only:
                    pos_col = col_vals[col_vals > 0]
                    if pos_col.numel() >= self.k:
                        t_col = torch.quantile(pos_col, quantile_levels)
                    else:
                        t_col = global_t.clone()
                else:
                    t_col = torch.quantile(col_vals, quantile_levels)
                t_mat[:, col] = t_col

        t_mat[0] = torch.clamp(t_mat[0], min=eps)
        for j in range(1, self.k - 1):
            t_mat[j] = torch.maximum(t_mat[j], t_mat[j - 1] + eps)

        self.thresholds.copy_(t_mat.to(self.thresholds.device))
        self.calibrated.fill_(True)
        return self.thresholds

    def apply_threshold_jitter(
        self, sigma_t: float, generator: Optional[torch.Generator] = None
    ) -> torch.Tensor:
        """
        Applies node-specific uniform jitter delta_t_j^{(i)} ~ U(-sigma_t, sigma_t)
        to quantization thresholds while preserving 0 < t_1 < ... < t_{k-1}.
        """
        if not bool(self.calibrated.item()):
            raise RuntimeError("Calibrate thresholds before applying threshold jitter.")
        if sigma_t <= 0.0:
            return self.thresholds

        noise = torch.empty_like(self.thresholds).uniform_(
            -sigma_t, sigma_t, generator=generator
        )
        jittered = self.thresholds + noise
        eps = 1e-6
        jittered[0] = torch.clamp(jittered[0], min=eps)
        for j in range(1, self.k - 1):
            jittered[j] = torch.maximum(jittered[j], jittered[j - 1] + eps)
        self.thresholds.copy_(jittered)
        return self.thresholds

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        if not bool(self.calibrated.item()):
            raise RuntimeError(
                "ActivationQuantizer must be calibrated before calling forward()."
            )
        indicators = (z.unsqueeze(1) >= self.thresholds.unsqueeze(0)).to(z.dtype)
        return indicators.sum(dim=1)


class SafetyNetFeaturePipeline:
    """
    Unified wrapper combining backbone classifier f_theta, forward-hook penultimate
    ReLU extractor phi(x), top-2 confidence ratio gate R(x), and Q_k quantizers.
    """

    def __init__(
        self,
        model: nn.Module,
        penultimate_layer: nn.Module,
        penultimate_dim: int,
        tau_r: float = 0.25,
        quant_levels: Tuple[int, ...] = (2, 4),
        per_channel: bool = True,
        positive_only: bool = True,
        device: Union[str, torch.device] = "cpu",
    ):
        self.device = torch.device(device)
        self.model = model.to(self.device)
        self.penultimate_dim = penultimate_dim
        self.extractor = PenultimateReLUExtractor(penultimate_layer, detach=True)
        self.ratio_gate = ConfidenceRatioGate(tau_r=tau_r).to(self.device)
        self.quantizers: Dict[int, ActivationQuantizer] = {
            k: ActivationQuantizer(
                k=k,
                num_features=penultimate_dim,
                per_channel=per_channel,
                positive_only=positive_only,
            ).to(self.device)
            for k in quant_levels
        }

    @torch.no_grad()
    def calibrate_from_loader(
        self, loader: DataLoader, max_samples: int = 20000
    ) -> Dict[str, Union[int, float, Dict[int, List[float]]]]:
        self.model.eval()
        collected_feats: List[torch.Tensor] = []
        total_correct = 0
        total_seen = 0

        for images, targets in loader:
            images = images.to(self.device, non_blocking=True)
            targets = targets.to(self.device, non_blocking=True)
            logits = self.model(images)
            preds = logits.argmax(dim=-1)
            correct_mask = preds.eq(targets)

            total_seen += int(targets.size(0))
            num_correct = int(correct_mask.sum().item())
            if num_correct > 0:
                phi_batch = self.extractor.features[correct_mask].cpu()
                collected_feats.append(phi_batch)
                total_correct += num_correct
                if total_correct >= max_samples:
                    break

        if not collected_feats:
            for images, _ in loader:
                images = images.to(self.device)
                _ = self.model(images)
                collected_feats.append(self.extractor.features.cpu())
                break

        all_phi = torch.cat(collected_feats, dim=0)[:max_samples].to(self.device)
        threshold_summary: Dict[int, List[float]] = {}
        for k, quantizer in self.quantizers.items():
            t_mat = quantizer.fit_quantiles(all_phi)
            threshold_summary[k] = [
                round(float(v), 6) for v in t_mat.mean(dim=1).cpu().tolist()
            ]

        return {
            "num_calibrated_samples": int(all_phi.size(0)),
            "train_subset_accuracy": round(100.0 * total_correct / max(1, total_seen), 2),
            "mean_quantile_thresholds": threshold_summary,
        }

    @torch.no_grad()
    def forward_inspect(self, images: torch.Tensor) -> Dict[str, torch.Tensor]:
        self.model.eval()
        images = images.to(self.device, non_blocking=True)
        logits = self.model(images)
        phi = self.extractor.features
        gate_out = self.ratio_gate(logits)

        result: Dict[str, torch.Tensor] = {
            "logits": logits,
            "phi": phi,
            **gate_out,
        }
        for k, quantizer in self.quantizers.items():
            if bool(quantizer.calibrated.item()):
                result[f"q_{k}"] = quantizer(phi)
        return result

    def close(self) -> None:
        self.extractor.close()