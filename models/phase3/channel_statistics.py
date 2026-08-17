"""Channel-statistics branch for Phase 3 E3."""
import torch
import torch.nn as nn


class ChannelStatisticsBranch(nn.Module):
    """Global-average-pooling channel gate."""

    def __init__(self, channels: int, embedding_dim: int = 16):
        super().__init__()
        hidden = max(embedding_dim, 4)
        self.net = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(channels, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, channels),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate = self.net(x).view(x.size(0), x.size(1), 1, 1)
        return x * gate

