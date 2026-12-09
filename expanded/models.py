"""CPU-friendly architectures for the expanded 12-channel surrogate.

All three models:
  * preserve the 15x15 spatial resolution (no downsampling of the output)
  * produce non-negative depths through a softplus output
  * hard-mask water bodies to exactly zero (the simulator forces lake cells to 0,
    so the surrogate must reproduce that constraint rather than learn it)
  * stay in the 10k-200k parameter range, which is what runs fast on a CPU
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

CHANNELS = 12
WATER_CHANNEL = 6
GRID = 15


class MaskedHead(nn.Module):
    """Softplus output multiplied by the land mask (1 - water body channel)."""

    def forward(self, logits: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        depth = F.softplus(logits)
        land = 1.0 - x[:, WATER_CHANNEL:WATER_CHANNEL + 1]
        return depth * land


class BaselineFCN(nn.Module):
    """The V1 topology (32-64-64-32-1, ReLU) widened to the 12-channel input.

    Kept as the reference point so the expanded gains can be attributed to data
    and architecture separately.
    """

    name = "baseline_fcn"

    def __init__(self, in_channels: int = CHANNELS):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(in_channels, 32, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(64, 32, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(32, 1, 1),
        )
        self.head = MaskedHead()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.body(x), x)


class _ResidualBlock(nn.Module):
    def __init__(self, width: int, dilation: int):
        super().__init__()
        self.conv1 = nn.Conv2d(width, width, 3, padding=dilation, dilation=dilation)
        self.norm1 = nn.BatchNorm2d(width)
        self.conv2 = nn.Conv2d(width, width, 3, padding=dilation, dilation=dilation)
        self.norm2 = nn.BatchNorm2d(width)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        out = F.relu(self.norm1(self.conv1(x)), inplace=True)
        out = self.norm2(self.conv2(out))
        return F.relu(out + residual, inplace=True)


class DilatedResidualCNN(nn.Module):
    """Residual CNN with an expanded receptive field.

    Dilations 1, 2, 4, 8 stack to a receptive field wider than the whole 15x15
    grid, so every cell can see the full upstream terrain - the information a
    flood depth at a cell actually depends on.
    """

    name = "dilated_residual_cnn"

    def __init__(self, in_channels: int = CHANNELS, width: int = 40,
                 dilations: tuple[int, ...] = (1, 2, 4, 8)):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, width, 3, padding=1),
            nn.BatchNorm2d(width), nn.ReLU(inplace=True),
        )
        self.blocks = nn.Sequential(
            *[_ResidualBlock(width, dilation) for dilation in dilations])
        self.head_conv = nn.Conv2d(width, 1, 1)
        self.head = MaskedHead()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.head_conv(self.blocks(self.stem(x))), x)


class LightUNet(nn.Module):
    """Two-level U-Net: one downsampling step, skip connection, bilinear up."""

    name = "light_unet"

    def __init__(self, in_channels: int = CHANNELS):
        super().__init__()
        self.enc1 = nn.Sequential(
            nn.Conv2d(in_channels, 16, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(16, 16, 3, padding=1), nn.ReLU(inplace=True),
        )
        self.enc2 = nn.Sequential(
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, 3, padding=1), nn.ReLU(inplace=True),
        )
        self.dec = nn.Sequential(
            nn.Conv2d(48, 24, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(24, 1, 1),
        )
        self.head = MaskedHead()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        low = self.enc1(x)
        deep = self.enc2(F.max_pool2d(low, 2))
        deep = F.interpolate(deep, size=low.shape[-2:], mode="bilinear",
                             align_corners=False)
        return self.head(self.dec(torch.cat([low, deep], dim=1)), x)


REGISTRY = {
    BaselineFCN.name: BaselineFCN,
    DilatedResidualCNN.name: DilatedResidualCNN,
    LightUNet.name: LightUNet,
}


def build(name: str, **kwargs) -> nn.Module:
    if name not in REGISTRY:
        raise KeyError(f"Unknown architecture {name!r}; have {sorted(REGISTRY)}")
    return REGISTRY[name](**kwargs)


def count_parameters(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters()
               if parameter.requires_grad)


def masked_mse(prediction: torch.Tensor, target: torch.Tensor,
               land: torch.Tensor) -> torch.Tensor:
    """MSE over land cells only; water bodies are masked out of both sides."""
    weight = land.expand_as(target)
    difference = (prediction - target) ** 2 * weight
    return difference.sum() / weight.sum().clamp_min(1.0)
