"""Unit tests for model."""
import unittest
import torch

from models.nafnet_sr import create_nafnet_sr, NAFNetSR


class TestNAFNetSR(unittest.TestCase):
    """Test NAFNetSR model."""
    
    def test_model_creation(self):
        """Test model instantiation."""
        model = create_nafnet_sr(scale=2, base_channels=32, num_blocks=8)
        self.assertIsInstance(model, NAFNetSR)
    
    def test_forward_pass_128(self):
        """Test forward pass for 128×128 input."""
        model = create_nafnet_sr()
        model.eval()
        
        x = torch.randn(2, 1, 128, 128)
        with torch.no_grad():
            y = model(x)
        
        self.assertEqual(y.shape, (2, 1, 256, 256))
    
    def test_forward_pass_256(self):
        """Test forward pass for 256×256 input."""
        model = create_nafnet_sr()
        model.eval()
        
        x = torch.randn(1, 1, 256, 256)
        with torch.no_grad():
            y = model(x)
        
        self.assertEqual(y.shape, (1, 1, 512, 512))
    
    def test_parameter_count(self):
        """Test parameter counting."""
        model = create_nafnet_sr(base_channels=32, num_blocks=8)
        params = model.count_parameters(model)
        
        self.assertIn('total', params)
        self.assertIn('trainable', params)
        self.assertGreater(params['total'], 0)
    
    def test_model_config(self):
        """Test model configuration export."""
        model = create_nafnet_sr(scale=2, base_channels=32, num_blocks=8)
        config = model.get_config()
        
        self.assertEqual(config['scale'], 2)
        self.assertEqual(config['base_channels'], 32)
        self.assertEqual(config['num_blocks'], 8)


if __name__ == '__main__':
    unittest.main()
