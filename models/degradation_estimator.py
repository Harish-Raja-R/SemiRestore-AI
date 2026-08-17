"""Optional compact degradation estimator for Phase 2."""
import torch
import torch.nn as nn


class DegradationEstimator(nn.Module):
    """Predict a compact degradation representation from restoration features."""

    def __init__(self, in_channels: int, embedding_dim: int = 16, hidden_dim: int = 64):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.net = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(in_channels, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, embedding_dim),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        if features.ndim != 4:
            raise ValueError(f"Expected BCHW features, got shape {tuple(features.shape)}")
        return self.net(features)


class DegradationPredictionHead(nn.Module):
    """Map a degradation embedding to known synthetic parameter targets."""

    def __init__(self, embedding_dim: int = 16, num_targets: int = 5):
        super().__init__()
        self.head = nn.Linear(embedding_dim, num_targets)

    def forward(self, embedding: torch.Tensor) -> torch.Tensor:
        return self.head(embedding)

