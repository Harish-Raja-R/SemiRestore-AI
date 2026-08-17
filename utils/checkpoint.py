"""Checkpoint saving and loading."""
import torch
import logging
from pathlib import Path
from typing import Dict, Any, Optional

logger = logging.getLogger(__name__)


def save_checkpoint(
    checkpoint_path: Path,
    model: torch.nn.Module,
    optimizer: Optional[torch.optim.Optimizer],
    scheduler: Optional[Any],
    scaler: Optional[torch.cuda.amp.GradScaler],
    epoch: int,
    global_step: int,
    best_metric: float,
    config: Dict,
    normalization_stats: Dict,
    seed: int
) -> None:
    """Save training checkpoint.
    
    Args:
        checkpoint_path: Path to save checkpoint
        model: Model to save
        optimizer: Optimizer state
        scheduler: Learning rate scheduler
        scaler: AMP scaler (if using mixed precision)
        epoch: Current epoch
        global_step: Current training step
        best_metric: Best validation metric
        config: Configuration dictionary
        normalization_stats: Normalization statistics
        seed: Random seed used
    """
    checkpoint_path = Path(checkpoint_path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    
    checkpoint = {
        'epoch': epoch,
        'global_step': global_step,
        'model_state': model.state_dict(),
        'best_metric': best_metric,
        'config': config,
        'normalization_stats': normalization_stats,
        'seed': seed
    }
    
    if optimizer is not None:
        checkpoint['optimizer_state'] = optimizer.state_dict()
    
    if scheduler is not None:
        checkpoint['scheduler_state'] = scheduler.state_dict()
    
    if scaler is not None:
        checkpoint['scaler_state'] = scaler.state_dict()
    
    torch.save(checkpoint, checkpoint_path)
    logger.info(f"Checkpoint saved: {checkpoint_path}")


def load_checkpoint(
    checkpoint_path: Path,
    model: torch.nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Optional[Any] = None,
    scaler: Optional[torch.cuda.amp.GradScaler] = None,
    device: Optional[str] = None
) -> Dict[str, Any]:
    """Load training checkpoint.
    
    Args:
        checkpoint_path: Path to checkpoint
        model: Model to load state into
        optimizer: Optimizer to load state into (optional)
        scheduler: Scheduler to load state into (optional)
        scaler: AMP scaler to load state into (optional)
        device: Device to load to (optional)
        
    Returns:
        Dictionary with checkpoint metadata
    """
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    model.load_state_dict(checkpoint['model_state'])
    
    if optimizer is not None and 'optimizer_state' in checkpoint:
        optimizer.load_state_dict(checkpoint['optimizer_state'])
    
    if scheduler is not None and 'scheduler_state' in checkpoint:
        scheduler.load_state_dict(checkpoint['scheduler_state'])
    
    if scaler is not None and 'scaler_state' in checkpoint:
        scaler.load_state_dict(checkpoint['scaler_state'])
    
    logger.info(f"Checkpoint loaded: {checkpoint_path}")
    
    return {
        'epoch': checkpoint.get('epoch', 0),
        'global_step': checkpoint.get('global_step', 0),
        'best_metric': checkpoint.get('best_metric', float('inf')),
        'config': checkpoint.get('config', {}),
        'normalization_stats': checkpoint.get('normalization_stats', {}),
        'seed': checkpoint.get('seed', 42)
    }
