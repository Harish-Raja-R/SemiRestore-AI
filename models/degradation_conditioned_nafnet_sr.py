"""NAFNet-SR with optional degradation feature modulation."""
from typing import Any, Dict, Optional

import torch
import torch.nn as nn

from .components import NAFNetBlock, PixelShuffleUpsampler
from .degradation_estimator import DegradationEstimator, DegradationPredictionHead
from .degradation_modulation import FeatureWiseAffineModulation


class DegradationConditionedNAFNetSR(nn.Module):
    """Phase 2 optional degradation-conditioned NAFNet-SR.

    This stays within the Phase 2 boundary: no attention, no multiscale branch,
    and no Phase 3 architecture components.
    """

    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
        base_channels: int = 32,
        num_blocks: int = 8,
        scale: int = 2,
        embedding_dim: int = 16,
        predict_degradation_params: bool = False,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.base_channels = base_channels
        self.num_blocks = num_blocks
        self.scale = scale
        self.embedding_dim = embedding_dim
        self.predict_degradation_params = predict_degradation_params

        self.input_conv = nn.Conv2d(in_channels, base_channels, 3, 1, 1)
        self.estimator = DegradationEstimator(base_channels, embedding_dim=embedding_dim)
        self.modulation = FeatureWiseAffineModulation(base_channels, embedding_dim=embedding_dim)
        self.blocks = nn.ModuleList([NAFNetBlock(base_channels) for _ in range(num_blocks)])
        self.output_conv = nn.Conv2d(base_channels, base_channels, 3, 1, 1)
        self.upsampler = PixelShuffleUpsampler(base_channels, out_channels)
        self.prediction_head = (
            DegradationPredictionHead(embedding_dim=embedding_dim)
            if predict_degradation_params
            else None
        )

    def forward(self, x: torch.Tensor, return_degradation: bool = False) -> torch.Tensor:
        if x.size(1) != self.in_channels:
            raise ValueError(f"Expected {self.in_channels} input channels, got {x.size(1)}")
        features = self.input_conv(x)
        residual = features
        embedding = self.estimator(features)
        features = self.modulation(features, embedding)
        for block in self.blocks:
            features = block(features)
        features = self.output_conv(features) + residual
        output = self.upsampler(features)
        if return_degradation:
            result: Dict[str, Optional[torch.Tensor]] = {
                "output": output,
                "degradation_embedding": embedding,
                "degradation_prediction": self.prediction_head(embedding) if self.prediction_head else None,
            }
            return result
        return output

    def get_config(self) -> Dict[str, Any]:
        return {
            "name": "DegradationConditionedNAFNetSR",
            "in_channels": self.in_channels,
            "out_channels": self.out_channels,
            "base_channels": self.base_channels,
            "num_blocks": self.num_blocks,
            "scale": self.scale,
            "embedding_dim": self.embedding_dim,
            "predict_degradation_params": self.predict_degradation_params,
        }


def create_degradation_conditioned_nafnet_sr(
    scale: int = 2,
    base_channels: int = 32,
    num_blocks: int = 8,
    embedding_dim: int = 16,
    predict_degradation_params: bool = False,
) -> DegradationConditionedNAFNetSR:
    return DegradationConditionedNAFNetSR(
        base_channels=base_channels,
        num_blocks=num_blocks,
        scale=scale,
        embedding_dim=embedding_dim,
        predict_degradation_params=predict_degradation_params,
    )
