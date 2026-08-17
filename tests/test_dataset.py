"""Unit tests for dataset module."""
import unittest
import tempfile
import numpy as np
from pathlib import Path

from data.dataset import create_train_val_split, PairedImageDataset
from data.normalization import Normalization
from data.augmentations import random_crop_paired
from utils.image_io import save_npy_image


class TestDataset(unittest.TestCase):
    """Test dataset functionality."""
    
    def setUp(self):
        """Create temporary dataset."""
        self.temp_dir = tempfile.TemporaryDirectory()
        self.temp_path = Path(self.temp_dir.name)
        
        # Create directories
        self.degraded_dir = self.temp_path / 'degraded'
        self.target_dir = self.temp_path / 'target'
        self.degraded_dir.mkdir()
        self.target_dir.mkdir()
        
        # Create dummy images
        for i in range(10):
            deg = np.random.rand(128, 128).astype(np.float32) * 0.5 + 0.25
            tgt = np.random.rand(256, 256).astype(np.float32) * 0.5 + 0.25
            
            save_npy_image(deg, self.degraded_dir / f'{i:06d}.npy')
            save_npy_image(tgt, self.target_dir / f'{i:06d}.npy')
    
    def tearDown(self):
        """Clean up."""
        self.temp_dir.cleanup()
    
    def test_train_val_split(self):
        """Test train/validation split."""
        train_pairs, val_pairs = create_train_val_split(
            self.degraded_dir, self.target_dir,
            validation_ratio=0.2, seed=42
        )
        
        self.assertEqual(len(train_pairs) + len(val_pairs), 10)
        self.assertEqual(len(train_pairs), 8)
        self.assertEqual(len(val_pairs), 2)
    
    def test_paired_image_dataset(self):
        """Test PairedImageDataset."""
        train_pairs, _ = create_train_val_split(
            self.degraded_dir, self.target_dir
        )
        
        norm = Normalization(
            mean=0.3, std=0.2, min_val=0.0, max_val=1.0,
            percentile_01=0.05, percentile_1=0.1,
            percentile_50=0.3, percentile_99=0.9, percentile_999=0.95
        )
        
        dataset = PairedImageDataset(
            train_pairs, norm, patch_size=64, scale=2
        )
        
        sample = dataset[0]
        self.assertIn('degraded', sample)
        self.assertIn('target', sample)
        self.assertEqual(sample['degraded'].shape, (1, 64, 64))
        self.assertEqual(sample['target'].shape, (1, 128, 128))
    
    def test_random_crop_paired(self):
        """Test aligned random cropping."""
        deg = np.random.rand(128, 128).astype(np.float32)
        tgt = np.random.rand(256, 256).astype(np.float32)
        
        deg_crop, tgt_crop = random_crop_paired(deg, tgt, patch_size=64, scale=2)
        
        self.assertEqual(deg_crop.shape, (64, 64))
        self.assertEqual(tgt_crop.shape, (128, 128))


if __name__ == '__main__':
    unittest.main()
