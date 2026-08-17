"""Two-level multi-scale processing for Phase 3 E4."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .local_branch import LocalRestorationBlock


class MultiScaleBranch(nn.Module):
    """Process half-resolution features and fuse them back."""

    def __init__(self, channels: int, levels: int = 2):
        super().__init__()
        if levels not in (1, 2):
            raise ValueError("Initial Phase 3 multiscale supports levels=1 or levels=2")
        self.levels = levels
        self.down = nn.Conv2d(channels, channels, 3, 2, 1)
        self.process = LocalRestorationBlock(channels)
        self.fuse = nn.Conv2d(channels * 2, channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        low = self.process(self.down(x))
        low = F.interpolate(low, size=x.shape[-2:], mode="bilinear", align_corners=False)
        return self.fuse(torch.cat([x, low], dim=1))

