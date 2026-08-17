"""Normalization statistics and operations."""
import numpy as np
import json
from pathlib import Path
from typing import Dict, Tuple, Optional
import logging

logger = logging.getLogger(__name__)


class Normalization:
    """Handles image normalization and denormalization."""
    
    def __init__(
        self,
        mean: float,
        std: float,
        min_val: float,
        max_val: float,
        percentile_01: float,
        percentile_1: float,
        percentile_50: float,
        percentile_99: float,
        percentile_999: float,
        epsilon: float = 1e-8
    ):
        """Initialize normalization statistics.
        
        Args:
            mean: Mean intensity
            std: Standard deviation
            min_val: Minimum value
            max_val: Maximum value
            percentile_01: 0.1 percentile
            percentile_1: 1 percentile
            percentile_50: 50 percentile (median)
            percentile_99: 99 percentile
            percentile_999: 99.9 percentile
            epsilon: Small value to avoid division by zero
        """
        self.mean = mean
        self.std = std
        self.min_val = min_val
        self.max_val = max_val
        self.percentile_01 = percentile_01
        self.percentile_1 = percentile_1
        self.percentile_50 = percentile_50
        self.percentile_99 = percentile_99
        self.percentile_999 = percentile_999
        self.epsilon = epsilon
    
    def normalize(self, x: np.ndarray) -> np.ndarray:
        """Normalize image.
        
        Args:
            x: Input image array
            
        Returns:
            Normalized image
        """
        return (x - self.mean) / (self.std + self.epsilon)
    
    def denormalize(self, x: np.ndarray) -> np.ndarray:
        """Denormalize image.
        
        Args:
            x: Normalized image array
            
        Returns:
            Denormalized image
        """
        return x * (self.std + self.epsilon) + self.mean
    
    def to_dict(self) -> Dict:
        """Convert to dictionary."""
        return {
            'mean': float(self.mean),
            'std': float(self.std),
            'min': float(self.min_val),
            'max': float(self.max_val),
            'percentile_01': float(self.percentile_01),
            'percentile_1': float(self.percentile_1),
            'percentile_50': float(self.percentile_50),
            'percentile_99': float(self.percentile_99),
            'percentile_999': float(self.percentile_999),
            'epsilon': float(self.epsilon)
        }
    
    @classmethod
    def from_dict(cls, data: Dict) -> 'Normalization':
        """Create from dictionary."""
        return cls(
            mean=data['mean'],
            std=data['std'],
            min_val=data['min'],
            max_val=data['max'],
            percentile_01=data['percentile_01'],
            percentile_1=data['percentile_1'],
            percentile_50=data['percentile_50'],
            percentile_99=data['percentile_99'],
            percentile_999=data['percentile_999'],
            epsilon=data.get('epsilon', 1e-8)
        )


def calculate_statistics(images: np.ndarray) -> Normalization:
    """Calculate normalization statistics from a set of images.
    
    Args:
        images: Array of images with shape (N, H, W)
        
    Returns:
        Normalization object with calculated statistics
    """
    images_flat = images.reshape(-1)
    
    mean = float(np.mean(images_flat))
    std = float(np.std(images_flat))
    min_val = float(np.min(images_flat))
    max_val = float(np.max(images_flat))
    percentile_01 = float(np.percentile(images_flat, 0.1))
    percentile_1 = float(np.percentile(images_flat, 1))
    percentile_50 = float(np.percentile(images_flat, 50))
    percentile_99 = float(np.percentile(images_flat, 99))
    percentile_999 = float(np.percentile(images_flat, 99.9))
    
    logger.info(f"Statistics - Mean: {mean:.6f}, Std: {std:.6f}")
    logger.info(f"Range: [{min_val:.6f}, {max_val:.6f}]")
    logger.info(f"Percentiles - 0.1%: {percentile_01:.6f}, 1%: {percentile_1:.6f}, "
                f"50%: {percentile_50:.6f}, 99%: {percentile_99:.6f}, 99.9%: {percentile_999:.6f}")
    
    return Normalization(
        mean=mean,
        std=std,
        min_val=min_val,
        max_val=max_val,
        percentile_01=percentile_01,
        percentile_1=percentile_1,
        percentile_50=percentile_50,
        percentile_99=percentile_99,
        percentile_999=percentile_999
    )


def save_normalization_stats(stats: Normalization, path: Path) -> None:
    """Save normalization statistics to JSON.
    
    Args:
        stats: Normalization object
        path: Output path
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(path, 'w') as f:
        json.dump(stats.to_dict(), f, indent=2)
    
    logger.info(f"Normalization stats saved to {path}")


def load_normalization_stats(path: Path) -> Normalization:
    """Load normalization statistics from JSON.
    
    Args:
        path: Path to stats JSON file
        
    Returns:
        Normalization object
    """
    path = Path(path)
    
    with open(path, 'r') as f:
        data = json.load(f)
    
    logger.info(f"Normalization stats loaded from {path}")
    
    return Normalization.from_dict(data)
