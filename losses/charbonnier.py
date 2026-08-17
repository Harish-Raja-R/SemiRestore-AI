"""Charbonnier loss for robust image restoration."""
import torch
import torch.nn as nn
import logging

logger = logging.getLogger(__name__)


class CharbonnierLoss(nn.Module):
    """Charbonnier loss: sqrt((x - y)^2 + epsilon^2).
    
    This loss is robust to outliers and commonly used in image restoration.
    """
    
    def __init__(self, epsilon: float = 1e-3, reduction: str = 'mean'):
        """Initialize Charbonnier loss.
        
        Args:
            epsilon: Small value for numerical stability
            reduction: 'mean' or 'sum'
        """
        super().__init__()
        self.epsilon = epsilon
        self.reduction = reduction
    
    def forward(self, prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Compute Charbonnier loss.
        
        Args:
            prediction: Predicted image
            target: Target image
            
        Returns:
            Loss value
        """
        diff = prediction - target
        loss = torch.sqrt(diff ** 2 + self.epsilon ** 2)
        
        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        else:
            raise ValueError(f"Unknown reduction: {self.reduction}")
