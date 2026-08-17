"""Model factory for phase-specific experiments."""
from typing import Dict

import torch.nn as nn

from .nafnet_sr import create_nafnet_sr
from .degradation_conditioned_nafnet_sr import create_degradation_conditioned_nafnet_sr


def create_model_from_config(config: Dict) -> nn.Module:
    data_config = config.get("data", {})
    model_config = config.get("model", {})
    name = model_config.get("name", "nafnet_sr")
    scale = int(model_config.get("scale", data_config.get("scale", 2)))
    base_channels = int(model_config.get("base_channels", 32))
    num_blocks = int(model_config.get("num_blocks", 8))

    if name == "nafnet_sr":
        return create_nafnet_sr(scale=scale, base_channels=base_channels, num_blocks=num_blocks)

    if name == "degradation_conditioned_nafnet_sr":
        deg_config = config.get("degradation_estimation", {})
        return create_degradation_conditioned_nafnet_sr(
            scale=scale,
            base_channels=base_channels,
            num_blocks=num_blocks,
            embedding_dim=int(deg_config.get("embedding_dim", 16)),
            predict_degradation_params=bool(deg_config.get("predict_synthetic_params", False)),
        )

    if name == "adaptive_restoration_sr":
        from .phase3.adaptive_restoration import AdaptiveRestorationSR

        return AdaptiveRestorationSR.from_config(config)

    raise ValueError(f"Unknown model name: {name}")

