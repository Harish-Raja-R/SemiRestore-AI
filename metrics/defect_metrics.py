"""Defect-preservation and fidelity diagnostics."""
import numpy as np
from typing import Dict, Tuple
import logging

logger = logging.getLogger(__name__)


def brightness_bias_check(
    prediction: np.ndarray,
    target: np.ndarray
) -> float:
    """Check for brightness bias.
    
    Args:
        prediction: Predicted image
        target: Target image
        
    Returns:
        Absolute difference in mean intensity
    """
    return float(np.abs(np.mean(prediction) - np.mean(target)))


def contrast_preservation_check(
    prediction: np.ndarray,
    target: np.ndarray
) -> float:
    """Check contrast preservation.
    
    Args:
        prediction: Predicted image
        target: Target image
        
    Returns:
        Ratio of prediction std to target std
    """
    pred_std = np.std(prediction)
    target_std = np.std(target)
    
    if target_std < 1e-10:
        return 1.0
    
    return float(pred_std / target_std)


def excessive_smoothing_check(
    prediction: np.ndarray,
    bicubic_baseline: np.ndarray
) -> float:
    """Check for excessive smoothing compared to bicubic.
    
    Lower high-frequency content indicates smoothing.
    
    Args:
        prediction: Predicted image
        bicubic_baseline: Bicubic upsampled reference
        
    Returns:
        High-frequency ratio (higher = less smoothing)
    """
    # Estimate high-frequency using Laplacian
    from scipy import ndimage
    
    pred_hf = np.abs(ndimage.laplace(prediction))
    bicubic_hf = np.abs(ndimage.laplace(bicubic_baseline))
    
    pred_hf_energy = np.mean(pred_hf)
    bicubic_hf_energy = np.mean(bicubic_hf)
    
    if bicubic_hf_energy < 1e-10:
        return 1.0
    
    return float(pred_hf_energy / bicubic_hf_energy)


def clipping_check(
    prediction: np.ndarray,
    target_range: Tuple[float, float] = (0.0, 1.0)
) -> Dict[str, float]:
    """Check for output clipping.
    
    Args:
        prediction: Predicted image
        target_range: Expected output range
        
    Returns:
        Dictionary with clipping statistics
    """
    below_min = np.mean(prediction < target_range[0])
    above_max = np.mean(prediction > target_range[1])
    
    return {
        'fraction_below_min': float(below_min),
        'fraction_above_max': float(above_max),
        'total_clipped': float(below_min + above_max)
    }


def fidelity_diagnostics(
    prediction: np.ndarray,
    target: np.ndarray,
    bicubic_baseline: np.ndarray,
    target_range: Tuple[float, float] = (0.0, 1.0)
) -> Dict[str, float]:
    """Comprehensive fidelity diagnostics.
    
    Args:
        prediction: Predicted image
        target: Target/ground truth image
        bicubic_baseline: Bicubic reference
        target_range: Expected output range
        
    Returns:
        Dictionary with diagnostic metrics
    """
    diagnostics = {
        'brightness_bias': brightness_bias_check(prediction, target),
        'contrast_ratio': contrast_preservation_check(prediction, target),
        'smoothing_ratio': excessive_smoothing_check(prediction, bicubic_baseline),
    }
    
    # Clipping
    clipping = clipping_check(prediction, target_range)
    diagnostics.update(clipping)
    
    # Check for excessive deviation from bicubic
    deviation_from_bicubic = np.mean(np.abs(prediction - bicubic_baseline))
    diagnostics['deviation_from_bicubic'] = float(deviation_from_bicubic)
    
    return diagnostics



