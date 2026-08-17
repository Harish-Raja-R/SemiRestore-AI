"""Feature fusion for Phase 3 branches."""
from typing import Iterable, List

import torch
import torch.nn as nn


class FeatureFusion(nn.Module):
    """Fuse same-resolution feature tensors with a 1x1 projection."""

    def __init__(self, channels: int, num_inputs: int):
        super().__init__()
        self.channels = channels
        self.num_inputs = num_inputs
        self.proj = nn.Conv2d(channels * num_inputs, channels, 1)

    def forward(self, features: Iterable[torch.Tensor]) -> torch.Tensor:
        feature_list: List[torch.Tensor] = list(features)
        if len(feature_list) != self.num_inputs:
            raise ValueError(f"Expected {self.num_inputs} feature tensors, got {len(feature_list)}")
        reference_shape = feature_list[0].shape
        for feature in feature_list:
            if feature.shape != reference_shape:
                raise ValueError("All feature tensors must have the same shape")
        return self.proj(torch.cat(feature_list, dim=1))

