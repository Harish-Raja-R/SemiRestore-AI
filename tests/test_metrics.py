"""Unit tests for metrics."""
import unittest
import numpy as np

from metrics.restoration import psnr, ssim, mae, calculate_batch_metrics
from metrics.edge_metrics import edge_f1, gradient_similarity


class TestMetrics(unittest.TestCase):
    """Test metric calculations."""
    
    def test_psnr(self):
        """Test PSNR calculation."""
        pred = np.ones((128, 128), dtype=np.float32) * 0.8
        target = np.ones((128, 128), dtype=np.float32) * 0.8
        
        p = psnr(pred, target)
        self.assertGreater(p, 50)  # Should be very high for identical images
    
    def test_ssim(self):
        """Test SSIM calculation."""
        pred = np.random.rand(128, 128).astype(np.float32)
        target = pred.copy()
        
        s = ssim(pred, target)
        self.assertAlmostEqual(s, 1.0, places=5)
    
    def test_mae(self):
        """Test MAE calculation."""
        pred = np.ones((128, 128), dtype=np.float32) * 0.5
        target = np.ones((128, 128), dtype=np.float32) * 0.5
        
        m = mae(pred, target)
        self.assertAlmostEqual(m, 0.0, places=6)
    
    def test_batch_metrics(self):
        """Test batch metric calculation."""
        pred = np.random.rand(10, 128, 128).astype(np.float32)
        target = np.random.rand(10, 128, 128).astype(np.float32)
        
        metrics = calculate_batch_metrics(pred, target)
        
        self.assertEqual(metrics['psnr'].shape, (10,))
        self.assertEqual(metrics['ssim'].shape, (10,))
        self.assertEqual(metrics['mae'].shape, (10,))
    
    def test_edge_f1(self):
        """Test Edge-F1 calculation."""
        pred = np.random.rand(128, 128).astype(np.float32)
        target = np.random.rand(128, 128).astype(np.float32)
        
        metrics = edge_f1(pred, target)
        
        self.assertIn('precision', metrics)
        self.assertIn('recall', metrics)
        self.assertIn('f1', metrics)
    
    def test_gradient_similarity(self):
        """Test gradient similarity."""
        pred = np.random.rand(128, 128).astype(np.float32)
        target = pred.copy()
        
        sim = gradient_similarity(pred, target)
        self.assertGreater(sim, 0.9)  # Should be high for identical images


if __name__ == '__main__':
    unittest.main()
