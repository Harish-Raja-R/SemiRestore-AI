"""Inference and evaluation script."""
import argparse
import logging
from pathlib import Path
import numpy as np
import time

import torch
import torch.nn as nn
from torch.cuda.amp import autocast

from utils.logging import setup_logging
from utils.checkpoint import load_checkpoint
from utils.image_io import load_npy_image, save_npy_image
from data.normalization import load_normalization_stats
from models.factory import create_model_from_config
import yaml

logger = logging.getLogger(__name__)


def evaluate_folder(
    input_dir: Path,
    output_dir: Path,
    model: nn.Module,
    normalization,
    config: dict,
    device: str
) -> dict:
    """Evaluate model on a folder of images.
    
    Args:
        input_dir: Input degraded images directory
        output_dir: Output directory for results
        model: Model to evaluate
        normalization: Normalization object
        config: Configuration
        device: Device to run on
        
    Returns:
        Results dictionary
    """
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    model.eval()
    
    input_files = sorted(input_dir.glob("*.npy"))
    logger.info(f"Processing {len(input_files)} images")
    
    latencies = []
    results = {
        'num_images': 0,
        'latency_stats': {},
        'invalid_outputs': 0
    }
    
    for idx, input_file in enumerate(input_files):
        if (idx + 1) % 50 == 0:
            logger.info(f"Processing {idx + 1}/{len(input_files)}")
        
        try:
            # Load and normalize
            input_img = load_npy_image(input_file)
            input_norm = normalization.normalize(input_img)
            
            # Convert to tensor
            input_tensor = torch.from_numpy(input_norm).unsqueeze(0).unsqueeze(0)  # (1, 1, H, W)
            input_tensor = input_tensor.to(device)
            
            # Inference
            with torch.inference_mode():
                with autocast(enabled=config['runtime'].get('amp', True)):
                    start_time = time.time()
                    output_tensor = model(input_tensor)
                    latency_ms = (time.time() - start_time) * 1000
            
            latencies.append(latency_ms)
            
            # Denormalize and convert to numpy
            output_np = output_tensor.squeeze().cpu().numpy()
            output_denorm = normalization.denormalize(output_np)
            
            # Clip to valid range
            output_clipped = np.clip(output_denorm, 0.0, 1.0)
            
            # Check for invalid outputs
            if np.isnan(output_clipped).any() or np.isinf(output_clipped).any():
                logger.warning(f"Invalid output for {input_file.name}: NaN/Inf detected")
                results['invalid_outputs'] += 1
                continue
            
            # Save
            output_file = output_dir / input_file.name
            save_npy_image(output_clipped, output_file)
            
            results['num_images'] += 1
            
        except Exception as e:
            logger.warning(f"Failed to process {input_file.name}: {e}")
            continue
    
    if latencies:
        results['latency_stats'] = {
            'mean_ms': float(np.mean(latencies)),
            'median_ms': float(np.median(latencies)),
            'std_ms': float(np.std(latencies)),
            'min_ms': float(np.min(latencies)),
            'max_ms': float(np.max(latencies))
        }
    
    return results


def main(
    input_dir: Path,
    output_dir: Path,
    weights: Path,
    config: Path,
    stats: Path,
    device_str: str = 'auto'
):
    """Main evaluation function."""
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
    model = create_model_from_config(cfg)
    model = model.to(device)
    
    # Load weights
    logger.info(f"Loading weights from {weights}")
    load_checkpoint(Path(weights), model, device=device)
    
    # Evaluate
    logger.info("Starting evaluation...")
    results = evaluate_folder(
        input_dir=Path(input_dir),
        output_dir=Path(output_dir),
        model=model,
        normalization=normalization,
        config=cfg,
        device=device
    )
    
    logger.info(f"Processed {results['num_images']} images")
    if results['latency_stats']:
        logger.info(f"Latency: {results['latency_stats']['mean_ms']:.2f} ms/image")
    if results['invalid_outputs'] > 0:
        logger.warning(f"Invalid outputs: {results['invalid_outputs']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate NAFNet-SR")
    parser.add_argument('--input_dir', required=True, help='Input directory')
    parser.add_argument('--output_dir', required=True, help='Output directory')
    parser.add_argument('--weights', required=True, help='Checkpoint path')
    parser.add_argument('--config', required=True, help='Config YAML file')
    parser.add_argument('--stats', required=True, help='Normalization stats JSON')
    parser.add_argument('--device', default='auto', help='Device (auto/cpu/cuda)')
    
    args = parser.parse_args()
    
    main(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        weights=args.weights,
        config=args.config,
        stats=args.stats,
        device_str=args.device
    )
