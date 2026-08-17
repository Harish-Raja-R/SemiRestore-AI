"""Feature-wise affine degradation modulation for Phase 2."""
import torch
import torch.nn as nn


class FeatureWiseAffineModulation(nn.Module):
    """Apply gamma(z) * F + beta(z) to restoration features."""

    def __init__(self, channels: int, embedding_dim: int = 16):
        super().__init__()
        self.channels = channels
        self.to_gamma_beta = nn.Linear(embedding_dim, channels * 2)

    def forward(self, features: torch.Tensor, embedding: torch.Tensor) -> torch.Tensor:
        if features.ndim != 4:
            raise ValueError(f"Expected BCHW features, got shape {tuple(features.shape)}")
        gamma_beta = self.to_gamma_beta(embedding)
        gamma, beta = gamma_beta.chunk(2, dim=1)
        gamma = gamma.view(features.size(0), self.channels, 1, 1)
        beta = beta.view(features.size(0), self.channels, 1, 1)
        return (1.0 + gamma) * features + beta

