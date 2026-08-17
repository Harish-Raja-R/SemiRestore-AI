"""Timing utilities for performance measurement."""
import time
import torch
from typing import List
import numpy as np


class TimingContext:
    """Context manager for measuring execution time."""
    
    def __init__(self):
        self.start_time = None
        self.elapsed = None
    
    def __enter__(self):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        self.start_time = time.time()
        return self
    
    def __exit__(self, *args):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        self.elapsed = time.time() - self.start_time
    
    def get_time_ms(self) -> float:
        """Get elapsed time in milliseconds."""
        return self.elapsed * 1000 if self.elapsed is not None else 0.0


def measure_inference_latency(
    model: torch.nn.Module,
    input_tensor: torch.Tensor,
    num_runs: int = 10,
    warmup_runs: int = 3
) -> dict:
    """Measure inference latency.
    
    Args:
        model: Model to benchmark
        input_tensor: Input tensor
        num_runs: Number of measurement runs
        warmup_runs: Number of warmup runs before measurement
        
    Returns:
        Dictionary with latency statistics
    """
    device = next(model.parameters()).device
    input_tensor = input_tensor.to(device)
    
    model.eval()
    
    # Warmup
    with torch.inference_mode():
        for _ in range(warmup_runs):
            _ = model(input_tensor)
    
    # Measurement
    times = []
    with torch.inference_mode():
        for _ in range(num_runs):
            with TimingContext() as timer:
                _ = model(input_tensor)
            times.append(timer.get_time_ms())
    
    return {
        'mean_ms': np.mean(times),
        'median_ms': np.median(times),
        'std_ms': np.std(times),
        'min_ms': np.min(times),
        'max_ms': np.max(times)
    }


def measure_model_memory(model: torch.nn.Module) -> dict:
    """Measure model memory usage.
    
    Args:
        model: Model to measure
        
    Returns:
        Dictionary with memory statistics
    """
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    # Estimate memory (float32 = 4 bytes per parameter)
    param_memory_mb = (total_params * 4) / (1024 * 1024)
    
    return {
        'total_parameters': total_params,
        'trainable_parameters': trainable_params,
        'estimated_model_memory_mb': param_memory_mb
    }
