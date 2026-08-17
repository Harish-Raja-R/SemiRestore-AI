"""Synthetic and measured degradation utilities for Phase 2."""
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np

try:
    from scipy import ndimage
except ImportError:  # pragma: no cover - exercised only in minimal runtimes
    ndimage = None


def _convolve2d_reflect(image: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    pad_h = kernel.shape[0] // 2
    pad_w = kernel.shape[1] // 2
    padded = np.pad(image, ((pad_h, pad_h), (pad_w, pad_w)), mode="reflect")
    output = np.zeros_like(image, dtype=np.float32)
    for row in range(image.shape[0]):
        for col in range(image.shape[1]):
            patch = padded[row : row + kernel.shape[0], col : col + kernel.shape[1]]
            output[row, col] = float(np.sum(patch * kernel))
    return output


def _gaussian_filter(image: np.ndarray, sigma: float) -> np.ndarray:
    if ndimage is not None:
        return ndimage.gaussian_filter(image, sigma=sigma).astype(np.float32)
    radius = max(1, int(3 * sigma))
    coords = np.arange(-radius, radius + 1, dtype=np.float32)
    kernel_1d = np.exp(-(coords * coords) / (2 * sigma * sigma))
    kernel_1d = kernel_1d / np.sum(kernel_1d)
    kernel = np.outer(kernel_1d, kernel_1d)
    return _convolve2d_reflect(image, kernel.astype(np.float32))


def _laplace(image: np.ndarray) -> np.ndarray:
    if ndimage is not None:
        return ndimage.laplace(image)
    kernel = np.array([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]], dtype=np.float32)
    return _convolve2d_reflect(image, kernel)


def _uniform_filter(image: np.ndarray, size: int) -> np.ndarray:
    if ndimage is not None:
        return ndimage.uniform_filter(image, size=size)
    kernel = np.ones((size, size), dtype=np.float32) / float(size * size)
    return _convolve2d_reflect(image, kernel)


@dataclass(frozen=True)
class Range:
    """Inclusive sampling range."""

    min: float
    max: float

    @classmethod
    def from_config(cls, config: Dict, key: str, default: Tuple[float, float]) -> "Range":
        value = config.get(key, {})
        if isinstance(value, dict):
            return cls(float(value.get("min", default[0])), float(value.get("max", default[1])))
        if isinstance(value, (list, tuple)) and len(value) == 2:
            return cls(float(value[0]), float(value[1]))
        return cls(float(default[0]), float(default[1]))

    def sample(self, rng: np.random.RandomState) -> float:
        return float(rng.uniform(self.min, self.max))


@dataclass(frozen=True)
class SyntheticDegradationConfig:
    """Configurable synthetic degradation ranges.

    The generated low-resolution input is intentionally not clipped. This keeps
    out-of-range values visible to the model and diagnostics.
    """

    enabled: bool = False
    probability: float = 0.5
    speckle_sigma: Range = Range(0.0, 0.25)
    gaussian_sigma: Range = Range(0.0, 0.08)
    blur_sigma: Range = Range(0.0, 1.5)
    intensity_gain: Range = Range(0.90, 1.10)
    intensity_offset: Range = Range(-0.03, 0.03)
    scale: int = 2

    @classmethod
    def from_dict(cls, config: Optional[Dict], scale: int = 2) -> "SyntheticDegradationConfig":
        config = config or {}
        return cls(
            enabled=bool(config.get("enabled", False)),
            probability=float(config.get("probability", 0.5)),
            speckle_sigma=Range.from_config(config, "speckle_sigma", (0.0, 0.25)),
            gaussian_sigma=Range.from_config(config, "gaussian_sigma", (0.0, 0.08)),
            blur_sigma=Range.from_config(config, "blur_sigma", (0.0, 1.5)),
            intensity_gain=Range.from_config(config, "intensity_gain", (0.90, 1.10)),
            intensity_offset=Range.from_config(config, "intensity_offset", (-0.03, 0.03)),
            scale=int(config.get("scale", scale)),
        )


def downsample_mean(image: np.ndarray, scale: int = 2) -> np.ndarray:
    """Downsample by local averaging when the dimensions are divisible by scale."""
    if scale <= 0:
        raise ValueError("scale must be positive")
    height, width = image.shape
    if height % scale != 0 or width % scale != 0:
        if ndimage is not None:
            zoom = (height // scale / height, width // scale / width)
            return ndimage.zoom(image, zoom=zoom, order=1).astype(np.float32)
        row_idx = np.linspace(0, height - 1, height // scale).astype(np.int64)
        col_idx = np.linspace(0, width - 1, width // scale).astype(np.int64)
        return image[np.ix_(row_idx, col_idx)].astype(np.float32)
    return image.reshape(height // scale, scale, width // scale, scale).mean(axis=(1, 3)).astype(np.float32)


def synthetic_degrade(
    clean_target: np.ndarray,
    config: SyntheticDegradationConfig,
    rng: np.random.RandomState,
    overrides: Optional[Dict[str, float]] = None,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Create a controlled degraded low-resolution input from a clean target.

    Pipeline:
    clean target -> optional Gaussian blur -> 2x downsample -> multiplicative
    speckle -> additive Gaussian noise -> optional gain/offset.
    """
    if clean_target.ndim != 2:
        raise ValueError(f"Expected a 2D grayscale target, got shape {clean_target.shape}")

    overrides = overrides or {}
    blur_sigma = float(overrides.get("blur_sigma", config.blur_sigma.sample(rng)))
    speckle_sigma = float(overrides.get("speckle_sigma", config.speckle_sigma.sample(rng)))
    gaussian_sigma = float(overrides.get("gaussian_sigma", config.gaussian_sigma.sample(rng)))
    gain = float(overrides.get("intensity_gain", config.intensity_gain.sample(rng)))
    offset = float(overrides.get("intensity_offset", config.intensity_offset.sample(rng)))

    work = clean_target.astype(np.float32, copy=True)
    if blur_sigma > 0.0:
        work = _gaussian_filter(work, sigma=blur_sigma).astype(np.float32)

    work = downsample_mean(work, scale=config.scale)

    if speckle_sigma > 0.0:
        work = work * (1.0 + speckle_sigma * rng.normal(0.0, 1.0, size=work.shape).astype(np.float32))

    if gaussian_sigma > 0.0:
        work = work + gaussian_sigma * rng.normal(0.0, 1.0, size=work.shape).astype(np.float32)

    work = gain * work + offset

    params = {
        "blur_sigma": blur_sigma,
        "speckle_sigma": speckle_sigma,
        "gaussian_sigma": gaussian_sigma,
        "intensity_gain": gain,
        "intensity_offset": offset,
        "scale": float(config.scale),
    }
    return work.astype(np.float32), params


def residual_statistics(degraded: np.ndarray, target: np.ndarray, scale: int = 2) -> Dict[str, float]:
    """Measure residual statistics after downsampling target to degraded size."""
    target_lr = downsample_mean(target.astype(np.float32), scale=scale)
    residual = degraded.astype(np.float32) - target_lr
    return {
        "residual_mean": float(np.mean(residual)),
        "residual_std": float(np.std(residual)),
        "residual_mae": float(np.mean(np.abs(residual))),
        "residual_min": float(np.min(residual)),
        "residual_max": float(np.max(residual)),
    }


def image_degradation_statistics(degraded: np.ndarray, target: np.ndarray, scale: int = 2) -> Dict[str, float]:
    """Compute evidence-based degradation descriptors for a paired sample."""
    degraded = degraded.astype(np.float32)
    target = target.astype(np.float32)
    grad_y, grad_x = np.gradient(degraded)
    high_freq = _laplace(degraded)
    local_mean = _uniform_filter(degraded, size=7)
    local_sq_mean = _uniform_filter(degraded * degraded, size=7)
    local_var = np.maximum(local_sq_mean - local_mean * local_mean, 0.0)

    stats = {
        "input_mean": float(np.mean(degraded)),
        "input_std": float(np.std(degraded)),
        "input_min": float(np.min(degraded)),
        "input_max": float(np.max(degraded)),
        "target_mean": float(np.mean(target)),
        "target_std": float(np.std(target)),
        "local_variance_mean": float(np.mean(local_var)),
        "high_frequency_energy": float(np.mean(np.abs(high_freq))),
        "edge_strength_mean": float(np.mean(np.sqrt(grad_x * grad_x + grad_y * grad_y))),
        "resolution_ratio": float(target.shape[0] / degraded.shape[0]),
    }
    stats.update(residual_statistics(degraded, target, scale=scale))
    return stats
