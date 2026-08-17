"""Phase 3 residual PixelShuffle reconstruction head."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..components import PixelShuffleUpsampler


class ResidualPixelShuffleReconstruction(nn.Module):
    """Predict residual correction added to bicubic-upsampled input."""

    def __init__(self, channels: int, out_channels: int = 1, scale: int = 2):
        super().__init__()
        self.scale = scale
        self.upsampler = PixelShuffleUpsampler(channels, out_channels)

    def forward(self, features: torch.Tensor, low_res_input: torch.Tensor) -> torch.Tensor:
        residual = self.upsampler(features)
        base = F.interpolate(low_res_input, scale_factor=self.scale, mode="bicubic", align_corners=False)
        return base + residual

