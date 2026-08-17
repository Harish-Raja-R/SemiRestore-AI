"""Configurable Phase 3 restoration architecture."""
from typing import Any, Dict, List

import torch
import torch.nn as nn

from ..components import NAFNetBlock
from .channel_statistics import ChannelStatisticsBranch
from .feature_fusion import FeatureFusion
from .local_branch import LocalBranch
from .multiscale import MultiScaleBranch
from .reconstruction import ResidualPixelShuffleReconstruction
from .window_attention import WindowAttentionBranch


class AdaptiveRestorationSR(nn.Module):
    """Incremental Phase 3 model with explicit branch switches."""

    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
        base_channels: int = 32,
        num_blocks: int = 4,
        scale: int = 2,
        local_branch: bool = True,
        window_attention: bool = False,
        channel_statistics: bool = False,
        multiscale: bool = False,
        window_size: int = 8,
        attention_heads: int = 4,
        channel_embedding_dim: int = 16,
        multiscale_levels: int = 2,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.base_channels = base_channels
        self.scale = scale
        self.enabled_components = {
            "local_branch": local_branch,
            "window_attention": window_attention,
            "channel_statistics": channel_statistics,
            "multiscale": multiscale,
        }

        self.shallow = nn.Conv2d(in_channels, base_channels, 3, 1, 1)
        self.backbone = nn.Sequential(*[NAFNetBlock(base_channels) for _ in range(num_blocks)])
        self.local = LocalBranch(base_channels, num_blocks=2) if local_branch else None
        self.attention = (
            WindowAttentionBranch(base_channels, window_size=window_size, num_heads=attention_heads)
            if window_attention
            else None
        )
        self.channel_gate = (
            ChannelStatisticsBranch(base_channels, embedding_dim=channel_embedding_dim)
            if channel_statistics
            else None
        )
        self.multiscale = MultiScaleBranch(base_channels, levels=multiscale_levels) if multiscale else None

        num_fusion_inputs = 1 + sum(1 for enabled in self.enabled_components.values() if enabled)
        self.fusion = FeatureFusion(base_channels, num_inputs=num_fusion_inputs)
        self.refine = nn.Conv2d(base_channels, base_channels, 3, 1, 1)
        self.reconstruction = ResidualPixelShuffleReconstruction(base_channels, out_channels, scale=scale)

    @classmethod
    def from_config(cls, config: Dict[str, Any]) -> "AdaptiveRestorationSR":
        model = config.get("model", {})
        attention = config.get("attention", {})
        channel = config.get("channel_branch", {})
        multiscale = config.get("multiscale", {})
        return cls(
            base_channels=int(model.get("base_channels", 32)),
            num_blocks=int(model.get("num_blocks", 4)),
            scale=int(model.get("scale", config.get("data", {}).get("scale", 2))),
            local_branch=bool(model.get("local_branch", True)),
            window_attention=bool(model.get("window_attention", attention.get("enabled", False))),
            channel_statistics=bool(model.get("channel_statistics", channel.get("enabled", False))),
            multiscale=bool(model.get("multiscale", multiscale.get("enabled", False))),
            window_size=int(attention.get("window_size", 8)),
            attention_heads=int(attention.get("num_heads", 4)),
            channel_embedding_dim=int(channel.get("embedding_dim", 16)),
            multiscale_levels=int(multiscale.get("levels", 2)),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.size(1) != self.in_channels:
            raise ValueError(f"Expected {self.in_channels} input channels, got {x.size(1)}")
        base = self.backbone(self.shallow(x))
        features: List[torch.Tensor] = [base]
        if self.local is not None:
            features.append(self.local(base))
        if self.attention is not None:
            features.append(self.attention(base))
        if self.channel_gate is not None:
            features.append(self.channel_gate(base))
        if self.multiscale is not None:
            features.append(self.multiscale(base))
        fused = self.refine(self.fusion(features)) + base
        return self.reconstruction(fused, x)

    def get_config(self) -> Dict[str, Any]:
        return {
            "name": "AdaptiveRestorationSR",
            "base_channels": self.base_channels,
            "scale": self.scale,
            "enabled_components": self.enabled_components,
        }

    @staticmethod
    def count_parameters(model: "AdaptiveRestorationSR") -> Dict[str, int]:
        total = sum(p.numel() for p in model.parameters())
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        return {"total": total, "trainable": trainable, "non_trainable": total - trainable}

