"""Bicubic baseline for 2× grayscale image upsampling."""
import argparse
import logging
import numpy as np
from pathlib import Path
from scipy import ndimage
import time
from typing import Optional

from utils.logging import setup_logging
from utils.image_io import load_npy_image, save_npy_image
from metrics.restoration import calculate_batch_metrics, compute_summary_statistics

logger = logging.getLogger(__name__)


def bicubic_upscale_2x(image: np.ndarray) -> np.ndarray:
    """Upscale image by 2× using bicubic interpolation.
    
    Args:
        image: Input grayscale image (H, W)
        
    Returns:
        Upscaled image (2H, 2W)
    """
    from scipy.ndimage import map_coordinates
    
    h, w = image.shape
    new_h, new_w = h * 2, w * 2
    
    # Create coordinate grid for output image
    y_coords = np.arange(new_h) / 2.0
    x_coords = np.arange(new_w) / 2.0
    
    # Map to input coordinates
    yy, xx = np.meshgrid(y_coords, x_coords, indexing='ij')
    coords = np.array([yy, xx])
    
    # Bicubic interpolation
    output = map_coordinates(image, coords, order=3, mode='reflect')
    
    return output


def process_bicubic_baseline(
    input_dir: Path,
    output_dir: Path,
    target_dir: Optional[Path] = None,
    save_numpy: bool = True
) -> dict:
    """Process all images with bicubic baseline.
    
    Args:
        input_dir: Directory with degraded images
        output_dir: Directory to save upscaled images
        target_dir: Optional directory with target images for evaluation
        save_numpy: Save outputs as .npy files
        
    Returns:
        Results dictionary
    """
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    results = {
        'num_images': 0,
        'latency_stats': {},
        'metrics': {}
    }
    
    # Find input images
    input_files = sorted(input_dir.glob("*.npy"))
    
    logger.info(f"Processing {len(input_files)} images with bicubic baseline")
    
    latencies = []
    
    for idx, input_file in enumerate(input_files):
        if (idx + 1) % 100 == 0:
            logger.info(f"Processing {idx + 1}/{len(input_files)}")
        
        # Load input
        try:
            input_img = load_npy_image(input_file)
        except Exception as e:
            logger.warning(f"Failed to load {input_file}: {e}")
            continue
        
        # Upscale
        start_time = time.time()
        output_img = bicubic_upscale_2x(input_img)
        latency_ms = (time.time() - start_time) * 1000
        latencies.append(latency_ms)
        
        # Save output
        output_file = output_dir / input_file.name
        save_npy_image(output_img, output_file)
        
        results['num_images'] += 1
    
    # Latency statistics
    if latencies:
        results['latency_stats'] = {
            'mean_ms': float(np.mean(latencies)),
            'median_ms': float(np.median(latencies)),
            'std_ms': float(np.std(latencies)),
            'min_ms': float(np.min(latencies)),
            'max_ms': float(np.max(latencies))
        }
    
    # Optional: evaluate against targets
    if target_dir is not None:
        target_dir = Path(target_dir)
        
        predictions = []
        targets = []
        
        for output_file in sorted(output_dir.glob("*.npy")):
            target_file = target_dir / output_file.name
            
            if not target_file.exists():
                logger.warning(f"Target not found for {output_file.name}")
                continue
            
            try:
                pred = np.load(output_file)
                tgt = np.load(target_file)
                predictions.append(pred)
                targets.append(tgt)
            except Exception as e:
                logger.warning(f"Failed to load pair {output_file.name}: {e}")
        
        if predictions:
            predictions = np.stack(predictions)
            targets = np.stack(targets)
            
            batch_metrics = calculate_batch_metrics(predictions, targets, data_range=1.0)
            
            results['metrics'] = {
                'psnr': compute_summary_statistics(batch_metrics['psnr']),
                'ssim': compute_summary_statistics(batch_metrics['ssim']),
                'mae': compute_summary_statistics(batch_metrics['mae'])
            }
            
            logger.info("Bicubic Baseline Evaluation Results:")
            logger.info(f"  PSNR: {results['metrics']['psnr']['mean']:.2f} dB")
            logger.info(f"  SSIM: {results['metrics']['ssim']['mean']:.4f}")
            logger.info(f"  MAE:  {results['metrics']['mae']['mean']:.6f}")
    
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Bicubic 2× upsampling baseline")
    parser.add_argument('--input_dir', required=True, help='Input degraded images directory')
    parser.add_argument('--output_dir', required=True, help='Output directory')
    parser.add_argument('--target_dir', default=None, help='Optional target directory for evaluation')
    
    args = parser.parse_args()
    
    setup_logging()
    
    results = process_bicubic_baseline(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        target_dir=args.target_dir
    )
    
    logger.info(f"Processed {results['num_images']} images")
    logger.info(f"Latency: {results['latency_stats'].get('mean_ms', 0):.2f} ms/image")



