"""SSIM loss for perceptual image quality."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class SSIMLoss(nn.Module):
    """Structural Similarity Index (SSIM) loss: 1 - SSIM(x, y).
    
    Measures structural similarity between images.
    """
    
    def __init__(
        self,
        window_size: int = 11,
        sigma: float = 1.5,
        reduction: str = 'mean'
    ):
        """Initialize SSIM loss.
        
        Args:
            window_size: Gaussian window size
            sigma: Gaussian standard deviation
            reduction: 'mean' or 'sum'
        """
        super().__init__()
        self.window_size = window_size
        self.sigma = sigma
        self.reduction = reduction
        
        # Create Gaussian window
        coords = torch.arange(window_size, dtype=torch.float32)
        coords -= (window_size - 1) / 2.0
        
        g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
        g = g / g.sum()
        
        window = g.unsqueeze(0) * g.unsqueeze(1)
        window = window.unsqueeze(0).unsqueeze(0)
        
        self.register_buffer('window', window)
    
    def _ssim(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        c1: float = 0.01,
        c2: float = 0.03
    ) -> torch.Tensor:
        """Compute SSIM map.
        
        Args:
            x: First image
            y: Second image
            c1: Regularization constant 1
            c2: Regularization constant 2
            
        Returns:
            SSIM map
        """
        # Pad window size
        pad = self.window_size // 2
        
        # Compute statistics with Gaussian weighting
        mu_x = F.conv2d(x, self.window, padding=pad, groups=x.size(1))
        mu_y = F.conv2d(y, self.window, padding=pad, groups=y.size(1))
        
        mu_x_sq = mu_x ** 2
        mu_y_sq = mu_y ** 2
        mu_xy = mu_x * mu_y
        
        sigma_x_sq = F.conv2d(x ** 2, self.window, padding=pad, groups=x.size(1)) - mu_x_sq
        sigma_y_sq = F.conv2d(y ** 2, self.window, padding=pad, groups=y.size(1)) - mu_y_sq
        sigma_xy = F.conv2d(x * y, self.window, padding=pad, groups=x.size(1)) - mu_xy
        
        # SSIM formula
        numerator = (2 * mu_xy + c1) * (2 * sigma_xy + c2)
        denominator = (mu_x_sq + mu_y_sq + c1) * (sigma_x_sq + sigma_y_sq + c2)
        
        ssim_map = numerator / (denominator + 1e-10)
        
        return ssim_map
    
    def forward(self, prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Compute SSIM loss.
        
        Args:
            prediction: Predicted image
            target: Target image
            
        Returns:
            Loss value (1 - SSIM)
        """
        ssim_map = self._ssim(prediction, target)
        
        if self.reduction == 'mean':
            return 1.0 - ssim_map.mean()
        elif self.reduction == 'sum':
            return 1.0 - ssim_map.sum()
        else:
            raise ValueError(f"Unknown reduction: {self.reduction}")
