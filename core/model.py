"""Fixed lightweight CNN architecture for fair CPU comparison (READ-ONLY)."""

from __future__ import annotations

import torch
import torch.nn as nn


class _FinalPool(nn.AdaptiveAvgPool2d):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.is_cuda and torch.are_deterministic_algorithms_enabled():
            # For 7 -> 4, both axes use [0:2], [1:4], [3:6], [5:7].
            # Excluding padding reproduces those bins without CUDA adaptive backward.
            return nn.functional.avg_pool2d(x, 3, stride=2, padding=1, count_include_pad=False)
        return super().forward(x)


class SmallCNN(nn.Module):
    """2-layer CNN (~38K params, ~153 KB float32) without stateful BatchNorm."""

    def __init__(self, num_classes: int = 10) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 28 -> 14
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 14 -> 7
            _FinalPool((4, 4)),  # -> 32 * 4 * 4 = 512
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 4 * 4, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


def build_model(num_classes: int = 10, seed: int | None = None) -> SmallCNN:
    """Build deterministic initial SmallCNN."""
    if seed is not None:
        torch.manual_seed(seed)
    return SmallCNN(num_classes=num_classes)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def clone_state(state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {k: v.detach().clone() for k, v in state.items()}
