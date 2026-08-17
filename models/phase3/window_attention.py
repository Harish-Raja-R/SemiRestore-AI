"""Lightweight non-overlapping window attention for Phase 3 E2."""
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def pad_to_window(x: torch.Tensor, window_size: int) -> Tuple[torch.Tensor, Tuple[int, int]]:
    if x.ndim != 4:
        raise ValueError(f"Expected BCHW tensor, got shape {tuple(x.shape)}")
    if window_size <= 0:
        raise ValueError("window_size must be positive")
    _, _, height, width = x.shape
    pad_h = (window_size - height % window_size) % window_size
    pad_w = (window_size - width % window_size) % window_size
    return F.pad(x, (0, pad_w, 0, pad_h)), (pad_h, pad_w)


def window_partition(x: torch.Tensor, window_size: int) -> torch.Tensor:
    bsz, channels, height, width = x.shape
    if height % window_size != 0 or width % window_size != 0:
        raise ValueError("height and width must be divisible by window_size")
    x = x.view(bsz, channels, height // window_size, window_size, width // window_size, window_size)
    x = x.permute(0, 2, 4, 3, 5, 1).contiguous()
    return x.view(-1, window_size * window_size, channels)


def window_reverse(windows: torch.Tensor, window_size: int, batch_size: int, height: int, width: int) -> torch.Tensor:
    channels = windows.shape[-1]
    x = windows.view(batch_size, height // window_size, width // window_size, window_size, window_size, channels)
    x = x.permute(0, 5, 1, 3, 2, 4).contiguous()
    return x.view(batch_size, channels, height, width)


class WindowAttentionBranch(nn.Module):
    """Residual multi-head attention inside local windows."""

    def __init__(self, channels: int, window_size: int = 8, num_heads: int = 4):
        super().__init__()
        if channels % num_heads != 0:
            raise ValueError("channels must be divisible by num_heads")
        self.channels = channels
        self.window_size = window_size
        self.norm = nn.LayerNorm(channels)
        self.attn = nn.MultiheadAttention(channels, num_heads, batch_first=True)
        self.proj = nn.Linear(channels, channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        padded, (pad_h, pad_w) = pad_to_window(x, self.window_size)
        bsz, _, height, width = padded.shape
        windows = window_partition(padded, self.window_size)
        windows_norm = self.norm(windows)
        attended, _ = self.attn(windows_norm, windows_norm, windows_norm, need_weights=False)
        windows = windows + self.proj(attended)
        restored = window_reverse(windows, self.window_size, bsz, height, width)
        if pad_h or pad_w:
            restored = restored[:, :, : x.shape[-2], : x.shape[-1]]
        return x + restored

