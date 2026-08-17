"""Main training script for NAFNet-SR."""
import argparse
import logging
import yaml
import json
from pathlib import Path
import numpy as np

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.cuda.amp import GradScaler, autocast
from torch.utils.tensorboard import SummaryWriter
import time

from utils.seed import set_seed
from utils.logging import setup_logging
from utils.checkpoint import save_checkpoint, load_checkpoint
from utils.timing import measure_inference_latency, measure_model_memory
from data.dataset import create_train_val_split, get_dataloader
from data.degradation import SyntheticDegradationConfig
from data.normalization import calculate_statistics, save_normalization_stats, load_normalization_stats
from data.augmentations import PairedAugmentation
from models.factory import create_model_from_config
from losses.combined import CombinedLoss
from metrics.restoration import calculate_batch_metrics, compute_summary_statistics

logger = logging.getLogger(__name__)


def load_config(config_path: Path) -> dict:
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def train_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    loss_fn: nn.Module,
    optimizer,
    scheduler,
    device: str,
    scaler,
    config: dict,
    epoch: int
) -> dict:
    """Train one epoch.
    
    Args:
        model: Model to train
        dataloader: Training dataloader
        loss_fn: Loss function
        optimizer: Optimizer
        scheduler: Learning rate scheduler
        device: Device to train on
        scaler: AMP scaler
        config: Configuration
        epoch: Epoch number
        
    Returns:
        Dictionary with epoch statistics
    """
    model.train()
    
    total_loss = 0.0
    num_batches = 0
    gradient_accumulation_steps = config['training'].get('gradient_accumulation_steps', 1)
    grad_clip = config['training'].get('gradient_clip', 1.0)
    
    for batch_idx, batch in enumerate(dataloader):
        degraded = batch['degraded'].to(device)
        target = batch['target'].to(device)
        
        # Forward pass with AMP
        with autocast(enabled=config['runtime'].get('amp', True)):
            pred = model(degraded)
            losses = loss_fn(pred, target)
            loss = losses['total'] / gradient_accumulation_steps
        
        # Backward pass
        scaler.scale(loss).backward()
        
        # Gradient accumulation
        if (batch_idx + 1) % gradient_accumulation_steps == 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()
        
        total_loss += losses['total'].item()
        num_batches += 1
        
        if (batch_idx + 1) % 50 == 0:
            logger.info(f"Epoch {epoch} [{batch_idx + 1}/{len(dataloader)}] "
                       f"Loss: {total_loss / num_batches:.6f}")
    
    scheduler.step()
    
    return {
        'loss': total_loss / num_batches,
        'learning_rate': optimizer.param_groups[0]['lr']
    }


@torch.no_grad()
def validate(
    model: nn.Module,
    dataloader: DataLoader,
    device: str,
    normalization,
    config: dict
) -> dict:
    """Validate model.
    
    Args:
        model: Model to validate
        dataloader: Validation dataloader
        device: Device to validate on
        normalization: Normalization object
        config: Configuration
        
    Returns:
        Dictionary with validation metrics
    """
    model.eval()
    
    all_predictions = []
    all_targets = []
    latencies = []
    
    for batch in dataloader:
        degraded = batch['degraded'].to(device)
        target = batch['target'].to(device)
        
        # Inference
        with autocast(enabled=config['runtime'].get('amp', True)):
            start = time.time()
            pred = model(degraded)
            latency = (time.time() - start) * 1000
        
        # Denormalize
        pred_np = pred.cpu().numpy()
        target_np = target.cpu().numpy()
        
        # Remove batch and channel dims for metric calculation
        for i in range(pred_np.shape[0]):
            pred_denorm = normalization.denormalize(pred_np[i, 0])
            target_denorm = normalization.denormalize(target_np[i, 0])
            
            # Clip to valid range
            pred_denorm = np.clip(pred_denorm, 0.0, 1.0)
            
            all_predictions.append(pred_denorm)
            all_targets.append(target_denorm)
            latencies.append(latency)
    
    predictions = np.stack(all_predictions)
    targets = np.stack(all_targets)
    
    # Calculate metrics
    batch_metrics = calculate_batch_metrics(predictions, targets, data_range=1.0)
    
    metrics = {
        'psnr': compute_summary_statistics(batch_metrics['psnr']),
        'ssim': compute_summary_statistics(batch_metrics['ssim']),
        'mae': compute_summary_statistics(batch_metrics['mae']),
        'latency_ms': {
            'mean': float(np.mean(latencies)),
            'median': float(np.median(latencies))
        }
    }
    
    return metrics


def main(config_path: Path, data_root: Path, output_dir: Path, resume: bool = False):
    """Main training function."""
    # Setup
    config = load_config(config_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    checkpoint_dir = output_dir / 'checkpoints'
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    
    tensorboard_dir = output_dir / 'tensorboard'
    tensorboard_dir.mkdir(parents=True, exist_ok=True)
    
    setup_logging(log_dir=output_dir)
    
    # Seed
    seed = config.get('seed', 42)
    set_seed(seed)
    logger.info(f"Seed: {seed}")
    
    # Device
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    logger.info(f"Device: {device}")
    
    # Data preparation
    data_root = Path(data_root)
    degraded_dir = data_root / 'train' / 'NoisyLR'
    target_dir = data_root / 'train' / 'GT'
    
    logger.info("Creating train/validation split...")
    train_pairs, val_pairs = create_train_val_split(
        degraded_dir=degraded_dir,
        target_dir=target_dir,
        validation_ratio=config['data'].get('validation_ratio', 0.2),
        seed=seed
    )
    
    # Normalization statistics
    norm_stats_path = output_dir / 'normalization_stats.json'
    
    if not norm_stats_path.exists():
        logger.info("Computing normalization statistics...")
        train_images = []
        for deg_path, _ in train_pairs[:500]:  # Sample for speed
            img = np.load(deg_path)
            train_images.append(img.flatten())
        
        train_images = np.concatenate(train_images)
        normalization = calculate_statistics(train_images[np.newaxis, :, :])
        save_normalization_stats(normalization, norm_stats_path)
    else:
        logger.info("Loading existing normalization statistics...")
        normalization = load_normalization_stats(norm_stats_path)
    
    # Create dataloaders
    augmentation = PairedAugmentation(h_flip=True, v_flip=True, rot90=True)
    synthetic_degradation = SyntheticDegradationConfig.from_dict(
        config.get('synthetic_degradation'),
        scale=config['data'].get('scale', 2)
    )
    if synthetic_degradation.enabled:
        logger.info(
            "Synthetic degradation enabled with probability %.2f",
            synthetic_degradation.probability
        )
    
    train_loader = get_dataloader(
        train_pairs,
        normalization,
        batch_size=config['training'].get('batch_size', 8),
        patch_size=config['data'].get('patch_size', 64),
        scale=config['data'].get('scale', 2),
        shuffle=True,
        augmentation=augmentation,
        synthetic_degradation=synthetic_degradation if synthetic_degradation.enabled else None,
        num_workers=config['runtime'].get('num_workers', 4),
        seed=seed
    )
    
    val_loader = get_dataloader(
        val_pairs,
        normalization,
        batch_size=1,
        patch_size=config['data'].get('patch_size', 64),
        scale=config['data'].get('scale', 2),
        shuffle=False,
        augmentation=None,
        use_full_image=True,
        num_workers=0
    )
    
    # Model
    logger.info("Creating NAFNet-SR model...")
    model = create_model_from_config(config)
    model = model.to(device)
    
    param_stats = model.count_parameters(model) if hasattr(model, 'count_parameters') else {
        'total': sum(p.numel() for p in model.parameters()),
        'trainable': sum(p.numel() for p in model.parameters() if p.requires_grad)
    }
    logger.info(f"Model parameters: {param_stats['total']:,}")
    
    # Loss, optimizer, scheduler
    loss_fn = CombinedLoss(
        charbonnier_weight=config['loss'].get('charbonnier_weight', 1.0),
        ssim_weight=config['loss'].get('ssim_weight', 0.2),
        charbonnier_epsilon=config['loss'].get('epsilon', 1e-3)
    )
    
    optimizer = AdamW(
        model.parameters(),
        lr=config['training'].get('learning_rate', 1e-4),
        weight_decay=config['training'].get('weight_decay', 1e-4)
    )
    
    num_epochs = config['training'].get('epochs', 200)
    warmup_epochs = config['training'].get('warmup_epochs', 5)
    
    scheduler = CosineAnnealingLR(optimizer, T_max=num_epochs - warmup_epochs)
    
    # AMP scaler
    scaler = GradScaler(enabled=config['runtime'].get('amp', True))
    
    # Resume from checkpoint
    start_epoch = 0
    best_psnr = 0.0
    
    if resume:
        latest_ckpt = checkpoint_dir / 'latest.pt'
        if latest_ckpt.exists():
            logger.info(f"Resuming from {latest_ckpt}")
            ckpt_info = load_checkpoint(
                latest_ckpt, model, optimizer, scheduler, scaler, device
            )
            start_epoch = ckpt_info['epoch'] + 1
            best_psnr = ckpt_info['best_metric']
    
    # TensorBoard writer
    writer = SummaryWriter(log_dir=tensorboard_dir)
    
    # Training loop
    logger.info("Starting training...")
    
    for epoch in range(start_epoch, num_epochs):
        logger.info(f"\nEpoch {epoch + 1}/{num_epochs}")
        
        # Warmup
        if epoch < warmup_epochs:
            lr = config['training'].get('learning_rate', 1e-4) * (epoch + 1) / warmup_epochs
            for param_group in optimizer.param_groups:
                param_group['lr'] = lr
        
        # Train
        train_stats = train_epoch(
            model, train_loader, loss_fn, optimizer, scheduler,
            device, scaler, config, epoch + 1
        )
        
        # Validate
        val_metrics = validate(model, val_loader, device, normalization, config)
        
        # Log
        val_psnr = val_metrics['psnr']['mean']
        
        logger.info(f"Train Loss: {train_stats['loss']:.6f}")
        logger.info(f"Val PSNR: {val_psnr:.2f} dB")
        logger.info(f"Val SSIM: {val_metrics['ssim']['mean']:.4f}")
        logger.info(f"Val MAE: {val_metrics['mae']['mean']:.6f}")
        
        writer.add_scalar('loss/train', train_stats['loss'], epoch)
        writer.add_scalar('metrics/psnr', val_psnr, epoch)
        writer.add_scalar('metrics/ssim', val_metrics['ssim']['mean'], epoch)
        writer.add_scalar('lr', train_stats['learning_rate'], epoch)
        
        # Checkpoint
        is_best = val_psnr > best_psnr
        if is_best:
            best_psnr = val_psnr
        
        save_checkpoint(
            checkpoint_path=checkpoint_dir / 'latest.pt',
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            epoch=epoch,
            global_step=epoch * len(train_loader),
            best_metric=best_psnr,
            config=config,
            normalization_stats=normalization.to_dict(),
            seed=seed
        )
        
        if is_best:
            save_checkpoint(
                checkpoint_path=checkpoint_dir / 'best.pt',
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                scaler=scaler,
                epoch=epoch,
                global_step=epoch * len(train_loader),
                best_metric=best_psnr,
                config=config,
                normalization_stats=normalization.to_dict(),
                seed=seed
            )
            logger.info(f"Best checkpoint saved (PSNR: {best_psnr:.2f})")
    
    writer.close()
    logger.info("Training complete!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train NAFNet-SR")
    parser.add_argument('--config', required=True, help='Config YAML file')
    parser.add_argument('--data_root', required=True, help='Data root directory')
    parser.add_argument('--output_dir', required=True, help='Output directory')
    parser.add_argument('--resume', action='store_true', help='Resume training')
    
    args = parser.parse_args()
    
    main(
        config_path=Path(args.config),
        data_root=Path(args.data_root),
        output_dir=Path(args.output_dir),
        resume=args.resume
    )
