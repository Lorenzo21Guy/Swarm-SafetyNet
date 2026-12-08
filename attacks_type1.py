#!/usr/bin/env python3
"""
attacks_type1.py — Reusable Type I Detector-Oblivious Attacks (Phases 2–5)
==========================================================================
Course: CSCI 6960 — Security and Privacy in Machine Learning (Fall 2026)
Author: Lorenzo Carta (cartal@rpi.edu, RCS ID: cartal)

Implements Type I (Detector-Oblivious White-Box Adversary) evasion attacks
specified in Section 2.2(1) and Section 5.1 of the proposal:
  1. Single-Step FGSM (l_inf) — Goodfellow et al., ICLR 2015
  2. Iterative DeepFool (l_2) — Moosavi-Dezfooli et al., CVPR 2016

All perturbations delta are crafted in unnormalized pixel space [0, 1] with
exact dataset mean/std normalization wrapping so ||x' - x||_p <= eps holds
strictly in [0, 1] image coordinates.
"""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from datasets import DATASET_STATS


def get_norm_tensors(
    dataset: str, device: torch.device
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Returns (mean, std) tensors of shape (1, 3, 1, 1) for CIFAR-10 or SVHN."""
    mean_tuple, std_tuple = DATASET_STATS[dataset.lower()]
    mean = torch.tensor(mean_tuple, dtype=torch.float32, device=device).view(1, 3, 1, 1)
    std = torch.tensor(std_tuple, dtype=torch.float32, device=device).view(1, 3, 1, 1)
    return mean, std


def denormalize(x_norm: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    """Maps normalized tensor back to [0, 1] pixel space."""
    return (x_norm * std + mean).clamp(0.0, 1.0)


def normalize(x_pixel: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    """Maps [0, 1] pixel tensor to normalized model input space."""
    return (x_pixel - mean) / std


def fgsm_linf_attack(
    model: nn.Module,
    images_norm: torch.Tensor,
    targets: torch.Tensor,
    dataset: str = "cifar10",
    eps: float = 8.0 / 255.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Type I Single-Step Fast Gradient Sign Method (FGSM, l_inf) in [0, 1] pixel space:
        x' = clip_{[0,1]}(x + eps * sign(grad_x L_CE(f_theta(x), y)))
    Uses float64 cross-entropy with sum reduction plus a Carlini-Wagner logit-margin
    fallback when softmax saturates in float32 (e.g., on VGG-16-BN or SVHN),
    preventing zero-gradient underflow.
    """
    model.eval()
    device = images_norm.device
    mean, std = get_norm_tensors(dataset, device)

    x_pixel = denormalize(images_norm.detach(), mean, std)
    x_adv = x_pixel.clone().detach().requires_grad_(True)

    logits = model(normalize(x_adv, mean, std))
    # Compute CE in float64 with sum reduction to avoid float32 softmax saturation
    loss_ce = F.cross_entropy(logits.double(), targets, reduction="sum")
    grad = torch.autograd.grad(
        loss_ce, x_adv, retain_graph=True, create_graph=False
    )[0]

    # For any ultra-confident sample where exp(-margin) still underflows,
    # fall back to the non-saturating logit margin loss: max_{c != y} z_c - z_y
    flat_max = grad.detach().abs().flatten(1).max(dim=1)[0]
    underflow_mask = flat_max < 1e-12
    if bool(underflow_mask.any().item()):
        batch_idx = torch.arange(logits.size(0), device=device)
        z_y = logits[batch_idx, targets]
        logits_other = logits.clone()
        logits_other[batch_idx, targets] = -1e9
        z_max_other = logits_other.max(dim=1)[0]
        margin_loss = (z_max_other - z_y).sum()
        grad_margin = torch.autograd.grad(
            margin_loss, x_adv, retain_graph=False, create_graph=False
        )[0]
        grad = torch.where(underflow_mask.view(-1, 1, 1, 1), grad_margin, grad)

    x_adv_pixel = (x_pixel + eps * grad.sign()).clamp(0.0, 1.0).detach()
    linf_norms = (x_adv_pixel - x_pixel).abs().flatten(1).max(dim=1)[0]
    adv_images_norm = normalize(x_adv_pixel, mean, std)
    return adv_images_norm, linf_norms


def deepfool_l2_attack(
    model: nn.Module,
    images_norm: torch.Tensor,
    dataset: str = "cifar10",
    num_classes: int = 10,
    max_iter: int = 50,
    overshoot: float = 0.02,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Type I Iterative DeepFool (l_2) attack (Moosavi-Dezfooli et al., CVPR 2016)
    operating in [0, 1] pixel space.
    Iteratively projects each active sample onto the closest linearized class
    decision boundary:
        dist_k = |f_k(x_i) - f_{orig}(x_i)| / ||w_k||_2
        r_i    = (dist_{\hat{l}} / ||w_{\hat{l}}||_2) * w_{\hat{l}}
               = (|f_{\hat{l}}(x_i) - f_{orig}(x_i)| / ||w_{\hat{l}}||_2^2) * w_{\hat{l}}
    until misclassification occurs or `max_iter` is reached.
    """
    model.eval()
    device = images_norm.device
    mean, std = get_norm_tensors(dataset, device)

    x0_pixel = denormalize(images_norm.detach(), mean, std)

    with torch.no_grad():
        init_logits = model(normalize(x0_pixel, mean, std))
        orig_preds = init_logits.argmax(dim=-1)

    x_curr = x0_pixel.clone().detach()

    for _ in range(max_iter):
        with torch.no_grad():
            curr_logits = model(normalize(x_curr, mean, std))
            curr_preds = curr_logits.argmax(dim=-1)
            active_mask = curr_preds.eq(orig_preds)
            if not bool(active_mask.any().item()):
                break

        active_indices = torch.nonzero(active_mask, as_tuple=False).squeeze(1)
        x_act = x_curr[active_indices].detach().requires_grad_(True)
        logits_act = model(normalize(x_act, mean, std))
        n_act = active_indices.size(0)
        orig_c = orig_preds[active_indices]

        # Compute gradient for the predicted original class f_{orig_c}(x)
        f_orig = logits_act[torch.arange(n_act, device=device), orig_c]
        grad_orig = torch.autograd.grad(
            f_orig.sum(), x_act, retain_graph=True, create_graph=False
        )[0]

        best_dist = torch.full((n_act,), float("inf"), device=device)
        best_w = torch.zeros_like(x_act)
        best_w_norm = torch.ones((n_act,), device=device)

        for k in range(num_classes):
            f_k = logits_act[:, k]
            grad_k = torch.autograd.grad(
                f_k.sum(), x_act, retain_graph=(k < num_classes - 1), create_graph=False
            )[0]

            w_k = grad_k - grad_orig
            f_diff = (f_k - f_orig).abs()
            w_norm = w_k.flatten(1).norm(p=2, dim=1).clamp_min(1e-8)
            dist_k = f_diff / w_norm

            # Exclude k == orig_c
            is_same_class = orig_c == k
            dist_k = torch.where(
                is_same_class, torch.full_like(dist_k, float("inf")), dist_k
            )

            better = dist_k < best_dist
            best_dist = torch.where(better, dist_k, best_dist)
            best_w = torch.where(better.view(-1, 1, 1, 1), w_k, best_w)
            best_w_norm = torch.where(better, w_norm, best_w_norm)

        # Since best_dist = |f_l - f_orig| / ||w_l||_2, we divide by ||w_l||_2 once more
        # so that r_i = (|f_l - f_orig| / ||w_l||_2^2) * w_l.
        step_scale = ((best_dist + 1e-4) / best_w_norm).view(-1, 1, 1, 1)
        r_i = step_scale * best_w

        # Step directly from x_curr with overshoot
        x_next = (x_curr[active_indices] + (1.0 + overshoot) * r_i.detach()).clamp(0.0, 1.0)
        x_curr[active_indices] = x_next

    x_adv_pixel = x_curr.detach()
    l2_norms = (x_adv_pixel - x0_pixel).flatten(1).norm(p=2, dim=1)
    adv_images_norm = normalize(x_adv_pixel, mean, std)
    return adv_images_norm, l2_norms