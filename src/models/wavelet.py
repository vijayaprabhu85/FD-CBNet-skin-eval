"""Fixed, differentiable Haar band split.

For a J-level Haar decomposition, reconstructing the image from the
approximation sub-band alone (all detail sub-bands set to zero) is exactly a
2^J x 2^J block average replicated back to full resolution. We therefore get
the low-frequency image x_L without any learnable parameters:

    x_L = Up_{2^J}( AvgPool_{2^J}(x) )        (inverse DWT of the LL^J band)
    x_H = x - x_L                             (sum of all detail bands)

x_L carries global shape and colour (asymmetry, blue-whitish veil,
regression); x_H carries fine texture (pigment network, dots and globules,
streaks, vessels). Because x_L + x_H = x, no information is discarded.
"""
from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class HaarBandSplit(nn.Module):
    def __init__(self, levels: int = 2) -> None:
        super().__init__()
        if levels < 1:
            raise ValueError("levels must be >= 1")
        self.levels = levels
        self.block = 2 ** levels

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        b, c, h, w = x.shape
        if h % self.block or w % self.block:
            raise ValueError(f"Input {h}x{w} not divisible by 2^J = {self.block}")
        low = F.avg_pool2d(x, kernel_size=self.block, stride=self.block)
        x_low = F.interpolate(low, scale_factor=self.block, mode="nearest")
        x_high = x - x_low
        return x_low, x_high

    @staticmethod
    def band_energy(x_high: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """Fraction of signal energy in the detail bands, per image (for analysis)."""
        num = x_high.pow(2).flatten(1).sum(1)
        den = x.pow(2).flatten(1).sum(1).clamp_min(1e-8)
        return num / den
