"""
Custom neural network modules for ablation study.

Each module is self-contained and can be evaluated independently.
Reference papers cited inline.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# DSConv — Dynamic Snake Convolution (ICCV 2023)
# Improves sensitivity to irregular tubular/curvilinear contours.
# Ref: https://arxiv.org/abs/2307.08388
# ponytail: simplified 2D version; full dynamic offset field is approximate.
# ---------------------------------------------------------------------------
class DSConv(nn.Module):
    """Dynamic Snake Convolution (simplified 2D variant).

    Learns a 1D snake-shaped receptive field along the dominant direction.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: int = 1,
    ):
        super().__init__()
        self.offset_conv = nn.Conv2d(in_channels, 2, kernel_size=3, padding=1, bias=True)
        self.deform_conv = nn.Conv2d(
            in_channels, out_channels, kernel_size, stride=stride, padding=padding
        )
        self.bn = nn.BatchNorm2d(out_channels)
        self.act = nn.SiLU()

        # Init offsets to zero → behaves like standard conv at start
        nn.init.zeros_(self.offset_conv.weight)
        nn.init.zeros_(self.offset_conv.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # ponytail: using torchvision deform_conv2d if available,
        # otherwise falling back to standard conv (no-op for correctness check)
        try:
            from torchvision.ops import deform_conv2d

            offset = self.offset_conv(x)  # (B, 2, H, W)
            # deform_conv2d expects (B, 2*kH*kW, H, W) offset — expand
            kH = kW = self.deform_conv.kernel_size[0]
            offset = offset.repeat(1, kH * kW, 1, 1)
            out = deform_conv2d(
                x, offset, self.deform_conv.weight, self.deform_conv.bias,
                stride=self.deform_conv.stride, padding=self.deform_conv.padding,
            )
        except ImportError:
            logger_warn = __import__("logging").getLogger(__name__)
            logger_warn.warning("torchvision not available; DSConv falling back to standard Conv2d")
            out = self.deform_conv(x)

        return self.act(self.bn(out))


# ---------------------------------------------------------------------------
# SimAM — Simple, Parameter-Free Attention Module (ICML 2021)
# Ref: https://proceedings.mlr.press/v139/yang21o.html
# No extra parameters — pure analytical attention.
# ---------------------------------------------------------------------------
class SimAM(nn.Module):
    """Parameter-free spatial attention via energy minimization."""

    def __init__(self, e_lambda: float = 1e-4):
        super().__init__()
        self.e_lambda = e_lambda

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        n = h * w - 1
        mean = x.mean(dim=[2, 3], keepdim=True)
        var = ((x - mean) ** 2).sum(dim=[2, 3], keepdim=True) / n
        e_inv = (x - mean) ** 2 / (4 * (var + self.e_lambda)) + 0.5
        return x * torch.sigmoid(e_inv)


# ---------------------------------------------------------------------------
# GhostConv — Ghost Module for efficient feature generation
# Ref: https://arxiv.org/abs/1911.11907
# ---------------------------------------------------------------------------
class GhostConv(nn.Module):
    """Ghost convolution: cheap linear operation produces extra feature maps."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 1,
        stride: int = 1,
        dw_size: int = 3,
        ratio: int = 2,
    ):
        super().__init__()
        init_channels = math.ceil(out_channels / ratio)
        new_channels = init_channels * (ratio - 1)

        self.primary = nn.Sequential(
            nn.Conv2d(in_channels, init_channels, kernel_size, stride=stride,
                      padding=kernel_size // 2, bias=False),
            nn.BatchNorm2d(init_channels),
            nn.SiLU(),
        )
        self.cheap = nn.Sequential(
            nn.Conv2d(init_channels, new_channels, dw_size,
                      stride=1, padding=dw_size // 2, groups=init_channels, bias=False),
            nn.BatchNorm2d(new_channels),
            nn.SiLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        primary = self.primary(x)
        cheap = self.cheap(primary)
        return torch.cat([primary, cheap], dim=1)
