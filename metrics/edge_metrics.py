"""Edge preservation and structural metrics."""
import numpy as np
from scipy import ndimage
import logging
from typing import Dict, Tuple

logger = logging.getLogger(__name__)


def sobel_edges(image: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Compute Sobel edges.
    
    Args:
        image: Input image (H, W)
        
    Returns:
        Tuple of (edge_map, edge_angles)
    """
    sx = ndimage.sobel(image, axis=0)
    sy = ndimage.sobel(image, axis=1)
    
    edge_map = np.sqrt(sx ** 2 + sy ** 2)
    edge_angles = np.arctan2(sy, sx)
    
    return edge_map, edge_angles


def edge_f1(
    prediction: np.ndarray,
    target: np.ndarray,
    threshold: float = 0.1
) -> Dict[str, float]:
    """Calculate edge F1 score.
    
    Args:
        prediction: Predicted image
        target: Target image
        threshold: Edge threshold
        
    Returns:
        Dictionary with precision, recall, F1
    """
    # Compute edges
    pred_edges, _ = sobel_edges(prediction)
    target_edges, _ = sobel_edges(target)
    
    # Binarize
    pred_edges_binary = (pred_edges > threshold).astype(np.float32)
    target_edges_binary = (target_edges > threshold).astype(np.float32)
    
    # Metrics
    tp = np.sum(pred_edges_binary * target_edges_binary)
    fp = np.sum(pred_edges_binary * (1 - target_edges_binary))
    fn = np.sum((1 - pred_edges_binary) * target_edges_binary)
    
    precision = tp / (tp + fp + 1e-10)
    recall = tp / (tp + fn + 1e-10)
    f1 = 2 * (precision * recall) / (precision + recall + 1e-10)
    
    return {
        'precision': float(precision),
        'recall': float(recall),
        'f1': float(f1)
    }


def gradient_similarity(
    prediction: np.ndarray,
    target: np.ndarray
) -> float:
    """Calculate gradient similarity.
    
    Args:
        prediction: Predicted image
        target: Target image
        
    Returns:
        Gradient similarity score (0-1)
    """
    # Sobel gradients
    pred_edges, _ = sobel_edges(prediction)
    target_edges, _ = sobel_edges(target)
    
    # Normalize
    pred_edges_norm = pred_edges / (np.max(pred_edges) + 1e-10)
    target_edges_norm = target_edges / (np.max(target_edges) + 1e-10)
    
    # Cosine similarity
    dot_product = np.sum(pred_edges_norm * target_edges_norm)
    norm_product = (np.sqrt(np.sum(pred_edges_norm ** 2)) *
                   np.sqrt(np.sum(target_edges_norm ** 2)))
    
    similarity = dot_product / (norm_product + 1e-10)
    
    return float(np.clip(similarity, 0.0, 1.0))


def compute_edge_metrics_batch(
    predictions: np.ndarray,
    targets: np.ndarray,
    threshold: float = 0.1
) -> Dict[str, np.ndarray]:
    """Compute edge metrics for batch.
    
    Args:
        predictions: Batch of predictions (N, H, W)
        targets: Batch of targets (N, H, W)
        threshold: Edge threshold
        
    Returns:
        Dictionary with metric arrays
    """
    n_images = predictions.shape[0]
    
    f1_vals = np.zeros(n_images)
    grad_sim_vals = np.zeros(n_images)
    
    for i in range(n_images):
        metrics = edge_f1(predictions[i], targets[i], threshold)
        f1_vals[i] = metrics['f1']
        grad_sim_vals[i] = gradient_similarity(predictions[i], targets[i])
    
    return {
        'edge_f1': f1_vals,
        'gradient_similarity': grad_sim_vals
    }



