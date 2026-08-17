"""NAFNet-SR: Image super-resolution using NAFNet-style restoration."""
import torch
import torch.nn as nn
import logging
from typing import Dict, Any

from .components import NAFNetBlock, PixelShuffleUpsampler

logger = logging.getLogger(__name__)


class NAFNetSR(nn.Module):
    """NAFNet-SR for 2× grayscale image super-resolution.
    
    Architecture:
    - Input: (B, 1, H, W) grayscale image
    - Output: (B, 1, 2H, 2W) upsampled grayscale image
    """
    
    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
        base_channels: int = 32,
        num_blocks: int = 8,
        scale: int = 2
    ):
        """Initialize NAFNet-SR.
        
        Args:
            in_channels: Number of input channels (1 for grayscale)
            out_channels: Number of output channels (1 for grayscale)
            base_channels: Number of base feature channels
            num_blocks: Number of NAFNet blocks
            scale: Super-resolution scale factor (2 for 2×)
        """
        super().__init__()
        
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.base_channels = base_channels
        self.num_blocks = num_blocks
        self.scale = scale
        
        # Feature extraction
        self.input_conv = nn.Conv2d(in_channels, base_channels, 3, 1, 1)
        
        # Restoration blocks
        self.blocks = nn.ModuleList([
            NAFNetBlock(base_channels)
            for _ in range(num_blocks)
        ])
        
        # Feature refinement
        self.output_conv = nn.Conv2d(base_channels, base_channels, 3, 1, 1)
        
        # Super-resolution head (PixelShuffle based)
        self.upsampler = PixelShuffleUpsampler(base_channels, out_channels)
        
        self._init_weights()
        
        logger.info(f"NAFNetSR created: {base_channels} channels, "
                   f"{num_blocks} blocks, {scale}× upsampling")
    
    def _init_weights(self):
        """Initialize network weights."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.
        
        Args:
            x: Input tensor (B, 1, H, W)
            
        Returns:
            Output tensor (B, 1, 2H, 2W)
        """
        # Input validation
        if x.size(1) != self.in_channels:
            raise ValueError(
                f"Expected {self.in_channels} input channels, got {x.size(1)}"
            )
        
        # Feature extraction
        features = self.input_conv(x)
        res = features
        
        # Restoration blocks
        for block in self.blocks:
            features = block(features)
        
        # Refinement
        features = self.output_conv(features)
        features = features + res  # Residual connection
        
        # Super-resolution
        output = self.upsampler(features)
        
        return output
    
    def get_config(self) -> Dict[str, Any]:
        """Return model configuration."""
        return {
            'name': 'NAFNetSR',
            'in_channels': self.in_channels,
            'out_channels': self.out_channels,
            'base_channels': self.base_channels,
            'num_blocks': self.num_blocks,
            'scale': self.scale
        }
    
    @staticmethod
    def count_parameters(model: 'NAFNetSR') -> Dict[str, int]:
        """Count model parameters.
        
        Args:
            model: NAFNetSR model instance
            
        Returns:
            Dictionary with parameter counts
        """
        total = sum(p.numel() for p in model.parameters())
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        
        return {
            'total': total,
            'trainable': trainable,
            'non_trainable': total - trainable
        }


def create_nafnet_sr(
    scale: int = 2,
    base_channels: int = 32,
    num_blocks: int = 8
) -> NAFNetSR:
    """Factory function to create NAFNet-SR model.
    
    Args:
        scale: Super-resolution scale factor
        base_channels: Number of base feature channels
        num_blocks: Number of restoration blocks
        
    Returns:
        NAFNetSR model instance
    """
    return NAFNetSR(
        in_channels=1,
        out_channels=1,
        base_channels=base_channels,
        num_blocks=num_blocks,
        scale=scale
    )
