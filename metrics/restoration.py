"""Image restoration quality metrics."""
import numpy as np
import torch
from typing import Dict, Tuple
import logging

logger = logging.getLogger(__name__)


def psnr(prediction: np.ndarray, target: np.ndarray, data_range: float = 1.0) -> float:
    """Calculate Peak Signal-to-Noise Ratio.
    
    Args:
        prediction: Predicted image
        target: Ground truth image
        data_range: Maximum possible value range
        
    Returns:
        PSNR in dB
    """
    mse = np.mean((prediction - target) ** 2)
    
    if mse < 1e-10:  # Avoid log(0)
        return 100.0
    
    return 20.0 * np.log10(data_range) - 10.0 * np.log10(mse)


def ssim(prediction: np.ndarray, target: np.ndarray, data_range: float = 1.0) -> float:
    """Calculate Structural Similarity Index.
    
    Args:
        prediction: Predicted image
        target: Ground truth image
        data_range: Maximum possible value range
        
    Returns:
        SSIM value (0-1)
    """
    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2
    
    mean_pred = np.mean(prediction)
    mean_target = np.mean(target)
    
    var_pred = np.var(prediction)
    var_target = np.var(target)
    var_both = np.mean((prediction - mean_pred) * (target - mean_target))
    
    numerator = (2 * mean_pred * mean_target + c1) * (2 * var_both + c2)
    denominator = (mean_pred ** 2 + mean_target ** 2 + c1) * (var_pred + var_target + c2)
    
    return numerator / (denominator + 1e-10)


def mae(prediction: np.ndarray, target: np.ndarray) -> float:
    """Calculate Mean Absolute Error.
    
    Args:
        prediction: Predicted image
        target: Ground truth image
        
    Returns:
        MAE value
    """
    return np.mean(np.abs(prediction - target))


def calculate_restoration_metrics(
    prediction: np.ndarray,
    target: np.ndarray,
    data_range: float = 1.0
) -> Dict[str, float]:
    """Calculate all restoration quality metrics.
    
    Args:
        prediction: Predicted image
        target: Ground truth image
        data_range: Maximum possible value range
        
    Returns:
        Dictionary of metric values
    """
    metrics = {
        'psnr': psnr(prediction, target, data_range),
        'ssim': ssim(prediction, target, data_range),
        'mae': mae(prediction, target)
    }
    
    return metrics


def calculate_batch_metrics(
    predictions: np.ndarray,
    targets: np.ndarray,
    data_range: float = 1.0
) -> Dict[str, np.ndarray]:
    """Calculate metrics per image in batch.
    
    Args:
        predictions: Batch of predictions (N, H, W)
        targets: Batch of targets (N, H, W)
        data_range: Maximum possible value range
        
    Returns:
        Dictionary with arrays of metric values
    """
    n_images = predictions.shape[0]
    
    psnr_vals = np.zeros(n_images)
    ssim_vals = np.zeros(n_images)
    mae_vals = np.zeros(n_images)
    
    for i in range(n_images):
        psnr_vals[i] = psnr(predictions[i], targets[i], data_range)
        ssim_vals[i] = ssim(predictions[i], targets[i], data_range)
        mae_vals[i] = mae(predictions[i], targets[i])
    
    return {
        'psnr': psnr_vals,
        'ssim': ssim_vals,
        'mae': mae_vals
    }


def compute_summary_statistics(
    metric_values: np.ndarray
) -> Dict[str, float]:
    """Compute summary statistics for metric values.
    
    Args:
        metric_values: Array of metric values
        
    Returns:
        Dictionary with summary statistics
    """
    return {
        'mean': float(np.mean(metric_values)),
        'median': float(np.median(metric_values)),
        'std': float(np.std(metric_values)),
        'min': float(np.min(metric_values)),
        'max': float(np.max(metric_values))
    }
