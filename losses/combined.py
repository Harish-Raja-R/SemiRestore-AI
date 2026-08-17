"""Combined loss function."""
import torch
import torch.nn as nn
from typing import Dict
import logging

from .charbonnier import CharbonnierLoss
from .ssim import SSIMLoss

logger = logging.getLogger(__name__)


class CombinedLoss(nn.Module):
    """Combined loss: Charbonnier + optional SSIM."""
    
    def __init__(
        self,
        charbonnier_weight: float = 1.0,
        ssim_weight: float = 0.0,
        charbonnier_epsilon: float = 1e-3,
        ssim_window_size: int = 11
    ):
        """Initialize combined loss.
        
        Args:
            charbonnier_weight: Weight for Charbonnier loss
            ssim_weight: Weight for SSIM loss
            charbonnier_epsilon: Epsilon for Charbonnier
            ssim_window_size: Window size for SSIM
        """
        super().__init__()
        
        self.charbonnier_weight = charbonnier_weight
        self.ssim_weight = ssim_weight
        
        self.charbonnier = CharbonnierLoss(epsilon=charbonnier_epsilon)
        self.ssim = SSIMLoss(window_size=ssim_window_size) if ssim_weight > 0 else None
        
        total_weight = charbonnier_weight + ssim_weight
        if total_weight <= 0:
            raise ValueError("Sum of loss weights must be positive")
        
        logger.info(f"CombinedLoss initialized: "
                   f"Charbonnier {charbonnier_weight}, SSIM {ssim_weight}")
    
    def forward(
        self,
        prediction: torch.Tensor,
        target: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        """Compute combined loss.
        
        Args:
            prediction: Predicted image
            target: Target image
            
        Returns:
            Dictionary with loss components
        """
        losses = {}
        
        # Charbonnier loss
        char_loss = self.charbonnier(prediction, target)
        losses['charbonnier'] = char_loss
        
        # SSIM loss
        ssim_loss = torch.tensor(0.0, device=prediction.device)
        if self.ssim is not None:
            ssim_loss = self.ssim(prediction, target)
        losses['ssim'] = ssim_loss
        
        # Total loss
        total = self.charbonnier_weight * char_loss + self.ssim_weight * ssim_loss
        losses['total'] = total
        
        return losses
