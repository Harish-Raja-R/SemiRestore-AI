"""NAFNet-SR model components and building blocks."""
import torch
import torch.nn as nn
import torch.nn.functional as F
import logging

logger = logging.getLogger(__name__)


class SimpleGate(nn.Module):
    """Simple gating mechanism."""
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1, x2 = x.chunk(2, dim=1)
        return x1 * x2


class NAFNetBlock(nn.Module):
    """NAFNet restoration block."""
    
    def __init__(self, channels: int, dw_size: int = 3):
        """Initialize NAFNet block.
        
        Args:
            channels: Number of channels
            dw_size: Depthwise kernel size
        """
        super().__init__()
        
        # Channel multiplier
        mult = 2
        
        # Depthwise convolution
        self.conv_block = nn.Sequential(
            nn.Conv2d(
                channels, channels * mult, 1, 1, 0, groups=1, bias=True
            ),
            SimpleGate(),
            nn.Conv2d(
                channels, channels, dw_size, 1, dw_size // 2,
                groups=channels, bias=True
            )
        )
        
        # Channel attention
        self.ca = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, channels, 1, 1, 0, bias=True)
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass with residual connection."""
        res = x
        x = self.conv_block(x)
        x = x * self.ca(x)
        return x + res


class PixelShuffleUpsampler(nn.Module):
    """2× upsampling using PixelShuffle."""
    
    def __init__(self, in_channels: int, out_channels: int = 1):
        """Initialize upsampler.
        
        Args:
            in_channels: Input channels
            out_channels: Output channels (usually 1 for grayscale)
        """
        super().__init__()
        
        # Conv to get 4 channels for PixelShuffle
        self.conv_before = nn.Conv2d(in_channels, in_channels * 4, 3, 1, 1)
        self.pixel_shuffle = nn.PixelShuffle(2)
        
        # Final conv to get desired output channels
        self.conv_after = nn.Conv2d(in_channels, out_channels, 3, 1, 1)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass."""
        x = self.conv_before(x)
        x = self.pixel_shuffle(x)
        x = self.conv_after(x)
        return x
