"""Dataset validation and inspection script."""
import argparse
import json
import logging
from pathlib import Path
import numpy as np
from collections import defaultdict

from utils.logging import setup_logging
from utils.image_io import load_npy_image, get_image_dimensions

logger = logging.getLogger(__name__)


def validate_paired_images(
    degraded_dir: Path,
    target_dir: Path,
    report_dir: Path,
    scale: int = 2
) -> dict:
    """Validate paired image dataset.
    
    Args:
        degraded_dir: Directory with degraded images
        target_dir: Directory with target images
        report_dir: Directory to save report
        scale: Expected scale factor
        
    Returns:
        Validation report
    """
    report_dir = Path(report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    
    degraded_dir = Path(degraded_dir)
    target_dir = Path(target_dir)
    
    report = {
        'timestamp': str(np.datetime64('now')),
        'dataset_structure': {},
        'image_count': {},
        'dimensions': defaultdict(int),
        'data_type': {},
        'value_statistics': {},
        'validation_errors': [],
        'warnings': []
    }
    
    # Find images
    degraded_files = sorted(degraded_dir.glob("*.npy"))
    target_files = sorted(target_dir.glob("*.npy"))
    
    logger.info(f"Found {len(degraded_files)} degraded images")
    logger.info(f"Found {len(target_files)} target images")
    
    report['image_count']['degraded_images'] = len(degraded_files)
    report['image_count']['target_images'] = len(target_files)
    
    if len(degraded_files) != len(target_files):
        report['validation_errors'].append(
            f"Degraded and target image counts mismatch: "
            f"{len(degraded_files)} vs {len(target_files)}"
        )
    
    # Validate each pair
    valid_pairs = 0
    for deg_file in degraded_files:
        # Check target exists
        tgt_file = target_dir / deg_file.name
        if not tgt_file.exists():
            report['validation_errors'].append(
                f"Target not found for {deg_file.name}"
            )
            continue
        
        try:
            # Load images
            deg_img = load_npy_image(deg_file)
            tgt_img = load_npy_image(tgt_file)
            
            # Validate dimensions
            deg_h, deg_w = deg_img.shape
            tgt_h, tgt_w = tgt_img.shape
            
            if deg_h * scale != tgt_h or deg_w * scale != tgt_w:
                report['validation_errors'].append(
                    f"{deg_file.name}: dimension mismatch. "
                    f"Degraded {(deg_h, deg_w)}, Target {(tgt_h, tgt_w)}, "
                    f"Expected {(deg_h*scale, deg_w*scale)}"
                )
                continue
            
            # Record dimensions
            dim_key = f"{deg_h}x{deg_w} -> {tgt_h}x{tgt_w}"
            report['dimensions'][dim_key] += 1
            
            # Record data type
            if deg_img.dtype.name not in report['data_type']:
                report['data_type'][deg_img.dtype.name] = 0
            report['data_type'][deg_img.dtype.name] += 1
            
            valid_pairs += 1
            
        except Exception as e:
            report['validation_errors'].append(
                f"{deg_file.name}: {type(e).__name__}: {str(e)}"
            )
    
    report['image_count']['valid_pairs'] = valid_pairs
    report['image_count']['invalid_pairs'] = len(degraded_files) - valid_pairs
    
    # Compute statistics on valid pairs
    if valid_pairs > 0:
        all_degraded = []
        all_targets = []
        
        for deg_file in degraded_files:
            tgt_file = target_dir / deg_file.name
            try:
                deg_img = load_npy_image(deg_file)
                tgt_img = load_npy_image(tgt_file)
                all_degraded.append(deg_img.flatten())
                all_targets.append(tgt_img.flatten())
            except:
                continue
        
        if all_degraded:
            all_degraded = np.concatenate(all_degraded)
            all_targets = np.concatenate(all_targets)
            
            report['value_statistics']['degraded'] = {
                'min': float(all_degraded.min()),
                'max': float(all_degraded.max()),
                'mean': float(all_degraded.mean()),
                'std': float(all_degraded.std()),
                'percentile_01': float(np.percentile(all_degraded, 0.1)),
                'percentile_1': float(np.percentile(all_degraded, 1)),
                'percentile_50': float(np.percentile(all_degraded, 50)),
                'percentile_99': float(np.percentile(all_degraded, 99)),
                'percentile_999': float(np.percentile(all_degraded, 99.9))
            }
            
            report['value_statistics']['target'] = {
                'min': float(all_targets.min()),
                'max': float(all_targets.max()),
                'mean': float(all_targets.mean()),
                'std': float(all_targets.std()),
                'percentile_01': float(np.percentile(all_targets, 0.1)),
                'percentile_1': float(np.percentile(all_targets, 1)),
                'percentile_50': float(np.percentile(all_targets, 50)),
                'percentile_99': float(np.percentile(all_targets, 99)),
                'percentile_999': float(np.percentile(all_targets, 99.9))
            }
    
    # Save report
    report_path = report_dir / 'dataset_validation_report.json'
    with open(report_path, 'w') as f:
        # Convert defaultdict to regular dict for JSON serialization
        report['dimensions'] = dict(report['dimensions'])
        json.dump(report, f, indent=2)
    
    logger.info(f"Validation report saved to {report_path}")
    
    # Print summary
    logger.info("=" * 60)
    logger.info("DATASET VALIDATION SUMMARY")
    logger.info("=" * 60)
    logger.info(f"Valid pairs: {valid_pairs}/{len(degraded_files)}")
    logger.info(f"Dimensions: {dict(report['dimensions'])}")
    
    if report['validation_errors']:
        logger.warning(f"Found {len(report['validation_errors'])} errors")
        for err in report['validation_errors'][:5]:
            logger.warning(f"  - {err}")
        if len(report['validation_errors']) > 5:
            logger.warning(f"  ... and {len(report['validation_errors']) - 5} more")
    
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Validate dataset")
    parser.add_argument('--degraded_dir', required=True, help='Degraded images directory')
    parser.add_argument('--target_dir', required=True, help='Target images directory')
    parser.add_argument('--report_dir', default='./artifacts/dataset_report',
                       help='Report output directory')
    parser.add_argument('--scale', type=int, default=2, help='Scale factor')
    
    args = parser.parse_args()
    
    setup_logging()
    
    validate_paired_images(
        degraded_dir=args.degraded_dir,
        target_dir=args.target_dir,
        report_dir=args.report_dir,
        scale=args.scale
    )
