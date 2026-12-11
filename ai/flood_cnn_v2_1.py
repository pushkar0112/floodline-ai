"""CNN V2.1 architecture for FLOODLINE AI.

Same controlled fully convolutional architecture as V2 (11->32->64->64->32->1),
paired with V2.1 hydrological invariance (channel 5 reserved zero) and
channel-6 lake masking.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class FloodCNNv2_1(nn.Module):
    """Fully convolutional V2.1 surrogate with channel-6 lake masking."""

    def __init__(self, in_channels: int = 11, hidden_channels: int = 32) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.hidden_channels = hidden_channels
        mid_channels = hidden_channels * 2

        self.network = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(hidden_channels, mid_channels, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(mid_channels, mid_channels, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(mid_channels, hidden_channels, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(hidden_channels, 1, kernel_size=1),
            nn.ReLU(),
        )
        nn.init.constant_(self.network[-2].bias, 0.1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        depth = self.network(x)
        land_mask = 1.0 - x[:, 6:7]
        return depth * land_mask
