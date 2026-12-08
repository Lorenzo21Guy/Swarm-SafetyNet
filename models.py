#!/usr/bin/env python3
"""
models.py — Reusable Backbone Architectures for 32x32 Inputs (Phases 1–5)
=========================================================================
Course: CSCI 6960 — Security and Privacy in Machine Learning (Fall 2026)
Author: Lorenzo Carta (cartal@rpi.edu, RCS ID: cartal)

Defines the two neural architectures specified in Section 4.3 of the proposal:
1. `ResNet20CIFAR`: 20-layer residual network following akamaster/pytorch_resnet_cifar10
   with 3 stages of n=3 basic blocks, channels {16, 32, 64}, and penultimate ReLU
   activation dimension m = 64 (`model.penultimate_relu`).
2. `VGG16BN_CIFAR`: VGG-16 with BatchNorm adapted for 32x32 CIFAR-10 / SVHN inputs
   with penultimate ReLU activation dimension m = 512 (`model.penultimate_relu`).
"""

from __future__ import annotations

from typing import List, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F


class LambdaLayer(nn.Module):
    """Identity/padding shortcut used in CIFAR-10 ResNet-20 (He et al. Option A)."""

    def __init__(self, lambd):
        super().__init__()
        self.lambd = lambd

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.lambd(x)


class BasicBlockCIFAR(nn.Module):
    """Standard 2-conv residual block for CIFAR-10 / SVHN ResNet-20."""
    expansion: int = 1

    def __init__(self, in_planes: int, planes: int, stride: int = 1, option: str = "A"):
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(planes)
        self.relu1 = nn.ReLU(inplace=False)
        self.conv2 = nn.Conv2d(
            planes, planes, kernel_size=3, stride=1, padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm2d(planes)
        self.shortcut: nn.Module = nn.Sequential()
        if stride != 1 or in_planes != planes:
            if option == "A":
                pad = planes // 4
                self.shortcut = LambdaLayer(
                    lambda x: F.pad(
                        x[:, :, ::2, ::2], (0, 0, 0, 0, pad, pad), "constant", 0
                    )
                )
            else:
                self.shortcut = nn.Sequential(
                    nn.Conv2d(in_planes, planes, kernel_size=1, stride=stride, bias=False),
                    nn.BatchNorm2d(planes),
                )
        self.out_relu = nn.ReLU(inplace=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.relu1(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = out + self.shortcut(x)
        out = self.out_relu(out)
        return out


class ResNet20CIFAR(nn.Module):
    """
    ResNet-20 for 32x32 images (akamaster/pytorch_resnet_cifar10 architecture).
    Exposes `self.penultimate_relu` producing phi(x) in R_{>=0}^{64} (m = 64).
    """

    def __init__(self, num_classes: int = 10, num_blocks: Tuple[int, int, int] = (3, 3, 3)):
        super().__init__()
        self.in_planes = 16
        self.num_classes = num_classes
        self.penultimate_dim = 64

        self.conv1 = nn.Conv2d(3, 16, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(16)
        self.stem_relu = nn.ReLU(inplace=False)

        self.layer1 = self._make_layer(16, num_blocks[0], stride=1)
        self.layer2 = self._make_layer(32, num_blocks[1], stride=2)
        self.layer3 = self._make_layer(64, num_blocks[2], stride=2)

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.penultimate_relu = nn.ReLU(inplace=False)
        self.linear = nn.Linear(64, num_classes)

        self._init_weights()

    def _make_layer(self, planes: int, num_blocks: int, stride: int) -> nn.Sequential:
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for s in strides:
            layers.append(BasicBlockCIFAR(self.in_planes, planes, s, option="A"))
            self.in_planes = planes * BasicBlockCIFAR.expansion
        return nn.Sequential(*layers)

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.stem_relu(self.bn1(self.conv1(x)))
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.avgpool(out)
        out = torch.flatten(out, 1)
        out = self.penultimate_relu(out)  # (B, 64), non-negative
        logits = self.linear(out)
        return logits


class VGG16BN_CIFAR(nn.Module):
    """
    VGG-16 with BatchNorm adapted for 32x32 CIFAR-10 / SVHN inputs.
    Exposes `self.penultimate_relu` producing phi(x) in R_{>=0}^{512} (m = 512).
    """

    VGG16_CFG: List[Union[int, str]] = [
        64, 64, "M",
        128, 128, "M",
        256, 256, 256, "M",
        512, 512, 512, "M",
        512, 512, 512, "M",
    ]

    def __init__(self, num_classes: int = 10, dropout: float = 0.5):
        super().__init__()
        self.num_classes = num_classes
        self.penultimate_dim = 512

        self.features = self._make_layers(self.VGG16_CFG)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc1 = nn.Linear(512, 512)
        self.bn_fc1 = nn.BatchNorm1d(512)
        self.penultimate_relu = nn.ReLU(inplace=False)
        self.dropout = nn.Dropout(p=dropout)
        self.classifier = nn.Linear(512, num_classes)

        self._init_weights()

    @staticmethod
    def _make_layers(cfg: List[Union[int, str]]) -> nn.Sequential:
        layers: List[nn.Module] = []
        in_channels = 3
        for v in cfg:
            if v == "M":
                layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
            else:
                v_int = int(v)
                layers.extend([
                    nn.Conv2d(in_channels, v_int, kernel_size=3, padding=1, bias=False),
                    nn.BatchNorm2d(v_int),
                    nn.ReLU(inplace=False),
                ])
                in_channels = v_int
        return nn.Sequential(*layers)

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, (nn.BatchNorm2d, nn.BatchNorm1d)):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.features(x)
        out = self.avgpool(out)
        out = torch.flatten(out, 1)
        out = self.fc1(out)
        out = self.bn_fc1(out)
        out = self.penultimate_relu(out)  # (B, 512), non-negative
        out = self.dropout(out)
        logits = self.classifier(out)
        return logits


def build_backbone(arch: str, num_classes: int = 10) -> Tuple[nn.Module, nn.Module, int]:
    """
    Instantiates the requested backbone and returns:
        (model, penultimate_relu_module, penultimate_dim_m)
    """
    arch_key = arch.lower()
    if arch_key == "resnet20":
        model = ResNet20CIFAR(num_classes=num_classes)
        return model, model.penultimate_relu, model.penultimate_dim
    if arch_key in ("vgg16_bn", "vgg16"):
        model = VGG16BN_CIFAR(num_classes=num_classes)
        return model, model.penultimate_relu, model.penultimate_dim
    raise ValueError(f"Unsupported architecture '{arch}'. Expected 'resnet20' or 'vgg16_bn'.")