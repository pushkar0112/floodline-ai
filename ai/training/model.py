"""Compact Residual CNN for 15x15 urban flood depth prediction."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ResidualBlock(nn.Module):
    """3x3 residual block preserving spatial dimensions (15x15) with zero pooling."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return F.relu(out + residual)


class ResidualFloodCNN(nn.Module):
    """Compact residual CNN mapping (B, 10, 15, 15) city tensors to (B, 1, 15, 15) depths.

    - Preserves exact 15x15 spatial resolution (no pooling or downsampling).
    - Enforces nonnegative predicted flood depths via final ReLU activation.
    - `hidden_channels` and `num_residual_blocks` are configurable for experiments.
    """

    def __init__(
        self,
        in_channels: int = 10,
        hidden_channels: int = 32,
        num_residual_blocks: int = 3,
    ) -> None:
        super().__init__()
        if hidden_channels < 1:
            raise ValueError("hidden_channels must be >= 1")
        if num_residual_blocks < 1:
            raise ValueError("num_residual_blocks must be >= 1")

        self.in_channels = in_channels
        self.hidden_channels = hidden_channels
        self.num_residual_blocks = num_residual_blocks

        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels, kernel_size=3, padding=1, bias=True),
            nn.ReLU(),
        )
        self.res_blocks = nn.Sequential(
            *(ResidualBlock(hidden_channels) for _ in range(num_residual_blocks))
        )
        self.head = nn.Conv2d(hidden_channels, 1, kernel_size=3, padding=1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.stem(x)
        feat = self.res_blocks(feat)
        depth = self.head(feat)
        return F.relu(depth)


def count_parameters(model: nn.Module) -> dict[str, int]:
    """Return total and trainable parameter counts for a PyTorch model."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": int(total), "trainable": int(trainable)}
