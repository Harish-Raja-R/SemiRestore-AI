"""Dataset loading and splitting."""
import numpy as np
import logging
from pathlib import Path
from typing import List, Tuple, Optional, Dict
import torch
from torch.utils.data import Dataset

from .normalization import Normalization
from .augmentations import PairedAugmentation, random_crop_paired
from .degradation import SyntheticDegradationConfig, synthetic_degrade

logger = logging.getLogger(__name__)


class PairedImageDataset(Dataset):
    """PyTorch dataset for paired degraded-target images."""
    
    def __init__(
        self,
        image_pairs: List[Tuple[Path, Path]],
        normalization: Normalization,
        patch_size: int = 64,
        scale: int = 2,
        augmentation: Optional[PairedAugmentation] = None,
        synthetic_degradation: Optional[SyntheticDegradationConfig] = None,
        use_full_image: bool = False,
        seed: int = 42
    ):
        """Initialize dataset.
        
        Args:
            image_pairs: List of (degraded_path, target_path) tuples
            normalization: Normalization object
            patch_size: Patch size for training (ignored if use_full_image=True)
            scale: Super-resolution scale factor
            augmentation: Augmentation pipeline
            use_full_image: Use full images instead of patches
            seed: Random seed for reproducibility
        """
        self.image_pairs = image_pairs
        self.normalization = normalization
        self.patch_size = patch_size
        self.scale = scale
        self.augmentation = augmentation
        self.synthetic_degradation = synthetic_degradation
        self.use_full_image = use_full_image
        self.rng = np.random.RandomState(seed)
        
        logger.info(f"Dataset initialized with {len(self.image_pairs)} image pairs")
        logger.info(f"Patch size: {patch_size}, Scale: {scale}x")
        logger.info(f"Full image mode: {use_full_image}")
    
    def __len__(self) -> int:
        return len(self.image_pairs)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """Get a training sample.
        
        Args:
            idx: Sample index
            
        Returns:
            Dictionary with 'degraded' and 'target' tensors
        """
        degraded_path, target_path = self.image_pairs[idx]
        
        # Load images
        degraded = np.load(degraded_path).astype(np.float32)
        target = np.load(target_path).astype(np.float32)
        
        # Real paired data remains the default. When enabled, synthetic
        # degradation occasionally replaces only the input, using the clean
        # target as the source and never creating synthetic semiconductor
        # content or defects.
        if (
            self.synthetic_degradation is not None
            and self.synthetic_degradation.enabled
            and self.rng.rand() < self.synthetic_degradation.probability
        ):
            degraded, degradation_params = synthetic_degrade(target, self.synthetic_degradation, self.rng)
        else:
            degradation_params = None

        # Apply geometric augmentations
        if self.augmentation is not None:
            degraded, target = self.augmentation(degraded, target, self.rng)
        
        # Extract patches
        if not self.use_full_image:
            degraded, target = random_crop_paired(
                degraded, target,
                self.patch_size,
                self.scale,
                self.rng
            )
        
        # Normalize
        degraded = self.normalization.normalize(degraded)
        target = self.normalization.normalize(target)
        
        # Convert to tensors with channel dimension
        degraded = torch.from_numpy(degraded).unsqueeze(0)  # (1, H, W)
        target = torch.from_numpy(target).unsqueeze(0)      # (1, 2H, 2W)
        
        if degradation_params is None:
            degradation_values = [0.0, 0.0, 0.0, 1.0, 0.0]
            is_synthetic = 0.0
        else:
            degradation_values = [
                degradation_params['speckle_sigma'],
                degradation_params['gaussian_sigma'],
                degradation_params['blur_sigma'],
                degradation_params['intensity_gain'],
                degradation_params['intensity_offset'],
            ]
            is_synthetic = 1.0

        sample = {
            'degraded': degraded,
            'target': target,
            'synthetic_degradation_params': torch.tensor(degradation_values, dtype=torch.float32),
            'is_synthetic': torch.tensor(is_synthetic, dtype=torch.float32),
        }
        return sample


def create_train_val_split(
    degraded_dir: Path,
    target_dir: Path,
    validation_ratio: float = 0.2,
    seed: int = 42,
    sort_filenames: bool = True
) -> Tuple[List[Tuple[Path, Path]], List[Tuple[Path, Path]]]:
    """Create deterministic train/validation split.
    
    Args:
        degraded_dir: Directory with degraded images
        target_dir: Directory with target images
        validation_ratio: Fraction for validation set
        seed: Random seed
        sort_filenames: Sort filenames before splitting
        
    Returns:
        Tuple of (train_pairs, val_pairs)
    """
    degraded_dir = Path(degraded_dir)
    target_dir = Path(target_dir)
    
    # Find all degraded images
    degraded_files = sorted(degraded_dir.glob("*.npy"))
    
    if not degraded_files:
        raise ValueError(f"No .npy files found in {degraded_dir}")
    
    # Match with target images
    pairs = []
    for deg_file in degraded_files:
        tgt_file = target_dir / deg_file.name
        if not tgt_file.exists():
            raise FileNotFoundError(f"Target not found for {deg_file.name}")
        pairs.append((deg_file, tgt_file))
    
    # Split
    rng = np.random.RandomState(seed)
    indices = np.arange(len(pairs))
    rng.shuffle(indices)
    
    split_idx = int(len(pairs) * (1 - validation_ratio))
    train_indices = indices[:split_idx]
    val_indices = indices[split_idx:]
    
    train_pairs = [pairs[i] for i in sorted(train_indices)]
    val_pairs = [pairs[i] for i in sorted(val_indices)]
    
    logger.info(f"Train/val split: {len(train_pairs)} / {len(val_pairs)} "
                f"(ratio {validation_ratio:.1%})")
    
    return train_pairs, val_pairs


def get_dataloader(
    image_pairs: List[Tuple[Path, Path]],
    normalization: Normalization,
    batch_size: int = 8,
    patch_size: int = 64,
    scale: int = 2,
    shuffle: bool = True,
    augmentation: Optional[PairedAugmentation] = None,
    synthetic_degradation: Optional[SyntheticDegradationConfig] = None,
    use_full_image: bool = False,
    num_workers: int = 4,
    pin_memory: bool = True,
    seed: int = 42
) -> torch.utils.data.DataLoader:
    """Create a PyTorch DataLoader.
    
    Args:
        image_pairs: List of (degraded_path, target_path) tuples
        normalization: Normalization object
        batch_size: Batch size
        patch_size: Patch size for training
        scale: Super-resolution scale factor
        shuffle: Shuffle training data
        augmentation: Augmentation pipeline
        use_full_image: Use full images
        num_workers: Number of worker processes
        pin_memory: Pin memory for faster GPU transfer
        seed: Random seed
        
    Returns:
        PyTorch DataLoader
    """
    dataset = PairedImageDataset(
        image_pairs=image_pairs,
        normalization=normalization,
        patch_size=patch_size,
        scale=scale,
        augmentation=augmentation,
        synthetic_degradation=synthetic_degradation,
        use_full_image=use_full_image,
        seed=seed
    )
    
    return torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory
    )
