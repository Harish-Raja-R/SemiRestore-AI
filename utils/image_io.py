"""Image loading and saving utilities."""
import numpy as np
from pathlib import Path
from typing import Tuple, Union
import logging

logger = logging.getLogger(__name__)


def load_npy_image(path: Union[str, Path]) -> np.ndarray:
    """Load grayscale image from .npy file.
    
    Args:
        path: Path to .npy file
        
    Returns:
        Image as numpy array with shape (H, W)
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Image file not found: {path}")
    
    img = np.load(path)
    
    if len(img.shape) != 2:
        raise ValueError(f"Expected 2D array, got shape {img.shape} from {path}")
    
    if not np.issubdtype(img.dtype, np.floating):
        raise ValueError(f"Expected floating point array, got dtype {img.dtype} from {path}")
    
    # Check for NaN/Inf
    if np.isnan(img).any():
        raise ValueError(f"Image contains NaN values: {path}")
    if np.isinf(img).any():
        raise ValueError(f"Image contains Inf values: {path}")
    
    return img


def save_npy_image(img: np.ndarray, path: Union[str, Path]) -> None:
    """Save grayscale image as .npy file.
    
    Args:
        img: Image array with shape (H, W)
        path: Output path
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, img)


def validate_image_dimensions(
    degraded: np.ndarray,
    target: np.ndarray,
    scale: int = 2
) -> Tuple[int, int]:
    """Validate paired image dimensions match expected scale.
    
    Args:
        degraded: Degraded image shape (H, W)
        target: Target image shape (H, W)
        scale: Expected scale factor (default 2)
        
    Returns:
        Tuple of (height, width) for degraded image
        
    Raises:
        ValueError: If dimensions don't match expected scale
    """
    deg_h, deg_w = degraded.shape[-2:]
    tgt_h, tgt_w = target.shape[-2:]
    
    if deg_h * scale != tgt_h or deg_w * scale != tgt_w:
        raise ValueError(
            f"Dimension mismatch: degraded {(deg_h, deg_w)} should match "
            f"target {(tgt_h, tgt_w)} at {scale}x scale. "
            f"Expected target to be {(deg_h*scale, deg_w*scale)}"
        )
    
    return (deg_h, deg_w)


def get_image_dimensions(root_dir: Path) -> dict:
    """Analyze image dimensions in a directory.
    
    Args:
        root_dir: Directory containing .npy files
        
    Returns:
        Dictionary with dimension statistics
    """
    root_dir = Path(root_dir)
    if not root_dir.exists():
        raise FileNotFoundError(f"Directory not found: {root_dir}")
    
    npy_files = list(root_dir.glob("*.npy"))
    if not npy_files:
        raise ValueError(f"No .npy files found in {root_dir}")
    
    dimensions = {}
    for npy_file in npy_files:
        try:
            img = np.load(npy_file)
            dims = img.shape
            if dims not in dimensions:
                dimensions[dims] = 0
            dimensions[dims] += 1
        except Exception as e:
            logger.warning(f"Failed to load {npy_file}: {e}")
    
    return dimensions
