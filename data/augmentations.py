"""Image augmentations for paired training data."""
import numpy as np
import logging
from typing import Tuple, Optional

logger = logging.getLogger(__name__)


class PairedAugmentation:
    """Applies aligned augmentations to paired input-target images."""
    
    def __init__(
        self,
        h_flip: bool = True,
        v_flip: bool = True,
        rot90: bool = True,
        scale: int = 2
    ):
        """Initialize augmentation pipeline.
        
        Args:
            h_flip: Enable horizontal flip
            v_flip: Enable vertical flip
            rot90: Enable 90-degree rotation
            scale: Super-resolution scale factor
        """
        self.h_flip = h_flip
        self.v_flip = v_flip
        self.rot90 = rot90
        self.scale = scale
    
    def __call__(
        self,
        degraded: np.ndarray,
        target: np.ndarray,
        rng: np.random.RandomState
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Apply augmentations to paired images.
        
        Args:
            degraded: Degraded image (H, W)
            target: Target image (2H, 2W)
            rng: Random number generator for reproducibility
            
        Returns:
            Tuple of augmented (degraded, target)
        """
        # Horizontal flip
        if self.h_flip and rng.rand() > 0.5:
            degraded = np.fliplr(degraded).copy()
            target = np.fliplr(target).copy()
        
        # Vertical flip
        if self.v_flip and rng.rand() > 0.5:
            degraded = np.flipud(degraded).copy()
            target = np.flipud(target).copy()
        
        # 90-degree rotation
        if self.rot90 and rng.rand() > 0.5:
            k = rng.randint(1, 4)  # 90, 180, or 270 degrees
            degraded = np.rot90(degraded, k).copy()
            target = np.rot90(target, k).copy()
        
        return degraded, target


def random_crop_paired(
    degraded: np.ndarray,
    target: np.ndarray,
    patch_size: int,
    scale: int = 2,
    rng: Optional[np.random.RandomState] = None
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract aligned random crops from paired images.
    
    Args:
        degraded: Degraded image (H, W)
        target: Target image (2H, 2W)
        patch_size: Patch size for degraded image
        scale: Super-resolution scale factor
        rng: Random number generator
        
    Returns:
        Tuple of cropped (degraded_patch, target_patch)
    """
    if rng is None:
        rng = np.random.RandomState()
    
    h_deg, w_deg = degraded.shape
    patch_size_target = patch_size * scale
    h_tgt, w_tgt = target.shape
    
    if patch_size > h_deg or patch_size > w_deg:
        raise ValueError(f"Patch size {patch_size} exceeds degraded image size {(h_deg, w_deg)}")
    
    # Random position for degraded image
    y_deg = rng.randint(0, h_deg - patch_size + 1)
    x_deg = rng.randint(0, w_deg - patch_size + 1)
    
    # Corresponding position for target image
    y_tgt = y_deg * scale
    x_tgt = x_deg * scale
    
    degraded_crop = degraded[y_deg:y_deg+patch_size, x_deg:x_deg+patch_size]
    target_crop = target[y_tgt:y_tgt+patch_size_target, x_tgt:x_tgt+patch_size_target]
    
    return degraded_crop, target_crop
