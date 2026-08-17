"""Validation script for post-training evaluation."""
import argparse
import logging
import json
from pathlib import Path
import numpy as np
import csv

import torch
from torch.cuda.amp import autocast
import yaml

from utils.logging import setup_logging
from utils.checkpoint import load_checkpoint
from utils.image_io import load_npy_image
from data.normalization import load_normalization_stats
from models.nafnet_sr import create_nafnet_sr
from metrics.restoration import calculate_batch_metrics, compute_summary_statistics
from metrics.edge_metrics import compute_edge_metrics_batch
from metrics.defect_metrics import fidelity_diagnostics

logger = logging.getLogger(__name__)


def validate_model(
    degraded_dir: Path,
    target_dir: Path,
    model: torch.nn.Module,
    normalization,
    config: dict,
    device: str,
    output_csv: Path
) -> dict:
    """Validate model on full validation set.
    
    Args:
        degraded_dir: Directory with degraded validation images
        target_dir: Directory with target validation images
        model: Model to validate
        normalization: Normalization object
        config: Configuration
        device: Device to run on
        output_csv: Path to save results CSV
        
    Returns:
        Results dictionary
    """
    degraded_dir = Path(degraded_dir)
    target_dir = Path(target_dir)
    
    model.eval()
    
    degraded_files = sorted(degraded_dir.glob("*.npy"))
    logger.info(f"Validating on {len(degraded_files)} images")
    
    all_predictions = []
    all_targets = []
    filenames = []
    latencies = []
    
    for idx, deg_file in enumerate(degraded_files):
        if (idx + 1) % 100 == 0:
            logger.info(f"Processing {idx + 1}/{len(degraded_files)}")
        
        tgt_file = target_dir / deg_file.name
        if not tgt_file.exists():
            logger.warning(f"Target not found for {deg_file.name}")
            continue
        
        try:
            # Load images
            deg_img = load_npy_image(deg_file)
            tgt_img = load_npy_image(tgt_file)
            
            # Normalize
            deg_norm = normalization.normalize(deg_img)
            
            # Convert to tensor
            deg_tensor = torch.from_numpy(deg_norm).unsqueeze(0).unsqueeze(0)
            deg_tensor = deg_tensor.to(device)
            
            # Inference
            import time
            with torch.inference_mode():
                with autocast(enabled=config['runtime'].get('amp', True)):
                    start_time = time.time()
                    pred_tensor = model(deg_tensor)
                    latency = (time.time() - start_time) * 1000
            
            # Denormalize
            pred_np = pred_tensor.squeeze().cpu().numpy()
            pred_denorm = normalization.denormalize(pred_np)
            pred_clipped = np.clip(pred_denorm, 0.0, 1.0)
            
            all_predictions.append(pred_clipped)
            all_targets.append(tgt_img)
            filenames.append(deg_file.name)
            latencies.append(latency)
            
        except Exception as e:
            logger.warning(f"Failed to process {deg_file.name}: {e}")
            continue
    
    if not all_predictions:
        raise ValueError("No valid predictions generated")
    
    predictions = np.stack(all_predictions)
    targets = np.stack(all_targets)
    
    # Calculate metrics
    batch_metrics = calculate_batch_metrics(predictions, targets, data_range=1.0)
    edge_metrics = compute_edge_metrics_batch(predictions, targets)
    
    results = {
        'num_images': len(predictions),
        'psnr': compute_summary_statistics(batch_metrics['psnr']),
        'ssim': compute_summary_statistics(batch_metrics['ssim']),
        'mae': compute_summary_statistics(batch_metrics['mae']),
        'edge_f1': compute_summary_statistics(edge_metrics['edge_f1']),
        'gradient_similarity': compute_summary_statistics(edge_metrics['gradient_similarity']),
        'latency_ms': {
            'mean': float(np.mean(latencies)),
            'median': float(np.median(latencies))
        }
    }
    
    # Save detailed results
    if output_csv:
        output_csv = Path(output_csv)
        output_csv.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_csv, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=[
                'filename', 'psnr', 'ssim', 'mae', 'edge_f1', 
                'gradient_similarity', 'latency_ms'
            ])
            writer.writeheader()
            
            for i in range(len(filenames)):
                writer.writerow({
                    'filename': filenames[i],
                    'psnr': f"{batch_metrics['psnr'][i]:.2f}",
                    'ssim': f"{batch_metrics['ssim'][i]:.4f}",
                    'mae': f"{batch_metrics['mae'][i]:.6f}",
                    'edge_f1': f"{edge_metrics['edge_f1'][i]:.4f}",
                    'gradient_similarity': f"{edge_metrics['gradient_similarity'][i]:.4f}",
                    'latency_ms': f"{latencies[i]:.2f}"
                })
        
        logger.info(f"Detailed results saved to {output_csv}")
    
    return results


def main(
    degraded_dir: Path,
    target_dir: Path,
    weights: Path,
    config: Path,
    stats: Path,
    output_csv: Path = None,
    device_str: str = 'auto'
):
    """Main validation function."""
    setup_logging()
    
    # Device
    if device_str == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    else:
        device = device_str
    logger.info(f"Device: {device}")
    
    # Load config
    with open(config, 'r') as f:
        cfg = yaml.safe_load(f)
    
    # Load normalization
    normalization = load_normalization_stats(Path(stats))
    
    # Create model
    model = create_nafnet_sr(
        scale=cfg['data'].get('scale', 2),
        base_channels=cfg['model'].get('base_channels', 32),
        num_blocks=cfg['model'].get('num_blocks', 8)
    )
    model = model.to(device)
    
    # Load weights
    logger.info(f"Loading weights from {weights}")
    load_checkpoint(Path(weights), model, device=device)
    
    # Validate
    logger.info("Starting validation...")
    results = validate_model(
        degraded_dir=Path(degraded_dir),
        target_dir=Path(target_dir),
        model=model,
        normalization=normalization,
        config=cfg,
        device=device,
        output_csv=output_csv
    )
    
    # Print results
    logger.info("=" * 60)
    logger.info("VALIDATION RESULTS")
    logger.info("=" * 60)
    logger.info(f"Images: {results['num_images']}")
    logger.info(f"PSNR: {results['psnr']['mean']:.2f} ± {results['psnr']['std']:.2f} dB")
    logger.info(f"SSIM: {results['ssim']['mean']:.4f} ± {results['ssim']['std']:.4f}")
    logger.info(f"MAE:  {results['mae']['mean']:.6f} ± {results['mae']['std']:.6f}")
    logger.info(f"Edge-F1: {results['edge_f1']['mean']:.4f}")
    logger.info(f"Gradient Similarity: {results['gradient_similarity']['mean']:.4f}")
    logger.info(f"Latency: {results['latency_ms']['mean']:.2f} ms/image")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Validate NAFNet-SR")
    parser.add_argument('--degraded_dir', required=True, help='Degraded images directory')
    parser.add_argument('--target_dir', required=True, help='Target images directory')
    parser.add_argument('--weights', required=True, help='Checkpoint path')
    parser.add_argument('--config', required=True, help='Config YAML file')
    parser.add_argument('--stats', required=True, help='Normalization stats JSON')
    parser.add_argument('--output_csv', default=None, help='Output CSV file')
    parser.add_argument('--device', default='auto', help='Device (auto/cpu/cuda)')
    
    args = parser.parse_args()
    
    main(
        degraded_dir=args.degraded_dir,
        target_dir=args.target_dir,
        weights=args.weights,
        config=args.config,
        stats=args.stats,
        output_csv=args.output_csv,
        device_str=args.device
    )
