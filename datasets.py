#!/usr/bin/env python3
"""
datasets.py — Reusable CIFAR-10 & SVHN Data Pipelines (Phases 1–5)
==================================================================
Course: CSCI 6960 — Security and Privacy in Machine Learning (Fall 2026)
Author: Lorenzo Carta (cartal@rpi.edu, RCS ID: cartal)

Provides standardized 32x32 data transforms and DataLoaders for:
- CIFAR-10 (50,000 train / 10,000 test, C = 10 classes)
- SVHN (73,257 train / 26,032 test cropped digits, C = 10 classes)
Reused across centralized baselines (Phase 1–2) and P2P Swarm Dirichlet
non-IID partitioning (Midpoint & Phases 3–5).
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
import torchvision
import torchvision.transforms as T

DATASET_STATS: Dict[str, Tuple[Tuple[float, float, float], Tuple[float, float, float]]] = {
    "cifar10": ((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    "svhn": ((0.4377, 0.4438, 0.4728), (0.1980, 0.2010, 0.1970)),
}


def set_global_seed(seed: int = 42) -> None:
    """Sets deterministic seeds across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def build_transforms(dataset: str) -> Tuple[T.Compose, T.Compose]:
    """
    Constructs (train_transform, eval_transform) for CIFAR-10 or SVHN (32x32).
    Note: SVHN digits are not horizontally flipped so digit labels remain valid.
    """
    dataset_key = dataset.lower()
    if dataset_key not in DATASET_STATS:
        raise ValueError(
            f"Unsupported dataset '{dataset}'. Expected one of {list(DATASET_STATS)}."
        )

    mean, std = DATASET_STATS[dataset_key]
    if dataset_key == "cifar10":
        train_transform = T.Compose([
            T.RandomCrop(32, padding=4),
            T.RandomHorizontalFlip(),
            T.ToTensor(),
            T.Normalize(mean, std),
        ])
    else:
        train_transform = T.Compose([
            T.RandomCrop(32, padding=2),
            T.ToTensor(),
            T.Normalize(mean, std),
        ])

    eval_transform = T.Compose([
        T.ToTensor(),
        T.Normalize(mean, std),
    ])
    return train_transform, eval_transform


def load_raw_datasets(
    dataset: str,
    data_dir: str = "./data",
    download: bool = True,
) -> Tuple[Dataset, Dataset, Dataset]:
    """
    Returns (train_set, calib_set, test_set) for CIFAR-10 or SVHN.
    - `train_set`: training split with random crop/flip augmentations.
    - `calib_set`: training split with deterministic eval transform (used for
      fitting empirical quantile thresholds {t_j} and RBF-SVM reference sets).
    - `test_set`: held-out test split with deterministic eval transform.
    """
    dataset_key = dataset.lower()
    train_tf, eval_tf = build_transforms(dataset_key)
    root = Path(data_dir) / dataset_key
    root.mkdir(parents=True, exist_ok=True)

    if dataset_key == "cifar10":
        train_set = torchvision.datasets.CIFAR10(
            root=str(root), train=True, transform=train_tf, download=download
        )
        calib_set = torchvision.datasets.CIFAR10(
            root=str(root), train=True, transform=eval_tf, download=False
        )
        test_set = torchvision.datasets.CIFAR10(
            root=str(root), train=False, transform=eval_tf, download=download
        )
    elif dataset_key == "svhn":
        train_set = torchvision.datasets.SVHN(
            root=str(root), split="train", transform=train_tf, download=download
        )
        calib_set = torchvision.datasets.SVHN(
            root=str(root), split="train", transform=eval_tf, download=False
        )
        test_set = torchvision.datasets.SVHN(
            root=str(root), split="test", transform=eval_tf, download=download
        )
    else:
        raise ValueError(f"Unsupported dataset: {dataset}")

    return train_set, calib_set, test_set


def build_dataloaders(
    dataset: str,
    data_dir: str = "./data",
    batch_size: int = 128,
    num_workers: int = 4,
    download: bool = True,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """Builds (train_loader, calib_loader, test_loader) for centralized or node runs."""
    train_set, calib_set, test_set = load_raw_datasets(
        dataset=dataset, data_dir=data_dir, download=download
    )
    pin = torch.cuda.is_available()
    train_loader = DataLoader(
        train_set,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin,
    )
    calib_loader = DataLoader(
        calib_set,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin,
    )
    test_loader = DataLoader(
        test_set,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin,
    )
    return train_loader, calib_loader, test_loader