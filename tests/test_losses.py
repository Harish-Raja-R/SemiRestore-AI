"""Unit tests for loss functions."""
import unittest
import torch

from losses.charbonnier import CharbonnierLoss
from losses.ssim import SSIMLoss
from losses.combined import CombinedLoss


class TestLosses(unittest.TestCase):
    """Test loss functions."""
    
    def test_charbonnier_loss(self):
        """Test Charbonnier loss."""
        loss_fn = CharbonnierLoss(epsilon=1e-3)
        
        pred = torch.randn(4, 1, 128, 128)
        target = torch.randn(4, 1, 128, 128)
        
        loss = loss_fn(pred, target)
        
        self.assertGreater(loss.item(), 0)
        self.assertFalse(torch.isnan(loss))
    
    def test_ssim_loss(self):
        """Test SSIM loss."""
        loss_fn = SSIMLoss(window_size=11)
        
        pred = torch.randn(2, 1, 128, 128)
        target = torch.randn(2, 1, 128, 128)
        
        loss = loss_fn(pred, target)
        
        self.assertGreater(loss.item(), 0)
        self.assertFalse(torch.isnan(loss))
    
    def test_combined_loss(self):
        """Test combined loss."""
        loss_fn = CombinedLoss(
            charbonnier_weight=1.0,
            ssim_weight=0.2
        )
        
        pred = torch.randn(4, 1, 128, 128)
        target = torch.randn(4, 1, 128, 128)
        
        losses = loss_fn(pred, target)
        
        self.assertIn('charbonnier', losses)
        self.assertIn('ssim', losses)
        self.assertIn('total', losses)
        self.assertFalse(torch.isnan(losses['total']))


if __name__ == '__main__':
    unittest.main()
