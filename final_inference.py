"""Final Phase 4 inference pipeline for grayscale 2x restoration."""
import argparse
import json
import time
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
import yaml

from data.normalization import load_normalization_stats
from models.factory import create_model_from_config
from phase4 import validate_outputs
from utils.checkpoint import load_checkpoint
from utils.image_io import load_npy_image, save_npy_image


def resolve_device(device_arg: str) -> str:
    if device_arg == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device_arg


def load_final_model(weights: Path, config_path: Path, device: str) -> Tuple[torch.nn.Module, Dict]:
    with open(config_path, "r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle) or {}
    model = create_model_from_config(config).to(device)
    load_checkpoint(weights, model, device=device)
    model.eval()
    return model, config


def infer_tensor(model: torch.nn.Module, tensor: torch.Tensor, precision: str) -> torch.Tensor:
    with torch.inference_mode():
        if precision in {"amp", "fp16"} and tensor.device.type == "cuda":
            dtype = torch.float16 if precision == "fp16" else torch.float16
            with torch.autocast(device_type="cuda", dtype=dtype):
                return model(tensor)
        if precision == "bf16" and tensor.device.type == "cuda":
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                return model(tensor)
        return model(tensor)


def full_image_inference(
    model: torch.nn.Module,
    image: np.ndarray,
    normalization,
    device: str,
    precision: str,
) -> Tuple[np.ndarray, float]:
    normalized = normalization.normalize(image.astype(np.float32))
    tensor = torch.from_numpy(normalized).unsqueeze(0).unsqueeze(0).to(device)
    if device == "cuda":
        torch.cuda.synchronize()
    start = time.perf_counter()
    output = infer_tensor(model, tensor, precision)
    if device == "cuda":
        torch.cuda.synchronize()
    latency_ms = (time.perf_counter() - start) * 1000
    restored = output.squeeze().detach().cpu().numpy()
    return np.clip(normalization.denormalize(restored), 0.0, 1.0).astype(np.float32), latency_ms


def tiled_inference(
    model: torch.nn.Module,
    image: np.ndarray,
    normalization,
    device: str,
    precision: str,
    tile_size: int,
    overlap: int,
    scale: int = 2,
) -> Tuple[np.ndarray, float]:
    if overlap < 0 or overlap >= tile_size:
        raise ValueError("overlap must be non-negative and smaller than tile_size")
    height, width = image.shape
    output = np.zeros((height * scale, width * scale), dtype=np.float32)
    weights = np.zeros_like(output)
    step = tile_size - overlap
    latencies = []
    for top in range(0, height, step):
        for left in range(0, width, step):
            bottom = min(top + tile_size, height)
            right = min(left + tile_size, width)
            tile = image[top:bottom, left:right]
            restored_tile, latency_ms = full_image_inference(model, tile, normalization, device, precision)
            latencies.append(latency_ms)
            ot, ol = top * scale, left * scale
            ob, oright = bottom * scale, right * scale
            output[ot:ob, ol:oright] += restored_tile[: ob - ot, : oright - ol]
            weights[ot:ob, ol:oright] += 1.0
    weights = np.maximum(weights, 1.0)
    return output / weights, float(sum(latencies))


def validate_input(image: np.ndarray, path: Path) -> None:
    if image.ndim != 2:
        raise ValueError(f"{path} is not a 2D grayscale array")
    if not np.issubdtype(image.dtype, np.floating):
        raise ValueError(f"{path} must contain floating point data")
    if not np.isfinite(image).all():
        raise ValueError(f"{path} contains NaN or Inf")


def run_final_inference(
    input_dir: Path,
    output_dir: Path,
    weights: Path,
    config_path: Path,
    stats_path: Path,
    device_arg: str = "auto",
    precision: str = "fp32",
    tiled: bool = False,
    tile_size: int = 256,
    overlap: int = 32,
) -> Dict:
    device = resolve_device(device_arg)
    model, config = load_final_model(weights, config_path, device)
    normalization = load_normalization_stats(stats_path)
    scale = int(config.get("model", {}).get("scale", config.get("data", {}).get("scale", 2)))
    output_dir.mkdir(parents=True, exist_ok=True)
    latencies = []
    failures = []

    input_files = sorted(input_dir.glob("*.npy"))
    for input_path in input_files:
        try:
            image = load_npy_image(input_path)
            validate_input(image, input_path)
            if tiled:
                restored, latency_ms = tiled_inference(model, image, normalization, device, precision, tile_size, overlap, scale)
            else:
                restored, latency_ms = full_image_inference(model, image, normalization, device, precision)
            expected_shape = (image.shape[0] * scale, image.shape[1] * scale)
            if restored.shape != expected_shape:
                raise ValueError(f"Expected output shape {expected_shape}, got {restored.shape}")
            save_npy_image(restored.astype(np.float32), output_dir / input_path.name)
            latencies.append(latency_ms)
        except Exception as exc:
            failures.append({"filename": input_path.name, "error": str(exc)})

    validation = validate_outputs(input_dir, output_dir, Path("results/phase4/final_output_validation.csv"), scale=scale)
    result = {
        "input_dir": str(input_dir),
        "output_dir": str(output_dir),
        "num_images": len(input_files),
        "successful_images": len(latencies),
        "failed_images": len(failures),
        "failures": failures,
        "precision": precision,
        "tiled": tiled,
        "latency_mean_ms": float(np.mean(latencies)) if latencies else "N/A",
        "latency_median_ms": float(np.median(latencies)) if latencies else "N/A",
        "latency_total_ms": float(np.sum(latencies)) if latencies else "N/A",
        "output_validation": validation,
    }
    Path("results/phase4").mkdir(parents=True, exist_ok=True)
    with open("results/phase4/final_inference_stats.json", "w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Run final selected model inference.")
    parser.add_argument("--input_dir", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--stats", required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--precision", default="fp32", choices=["fp32", "amp", "fp16", "bf16"])
    parser.add_argument("--tiled", action="store_true")
    parser.add_argument("--tile_size", type=int, default=256)
    parser.add_argument("--overlap", type=int, default=32)
    args = parser.parse_args()
    result = run_final_inference(
        input_dir=Path(args.input_dir),
        output_dir=Path(args.output_dir),
        weights=Path(args.weights),
        config_path=Path(args.config),
        stats_path=Path(args.stats),
        device_arg=args.device,
        precision=args.precision,
        tiled=args.tiled,
        tile_size=args.tile_size,
        overlap=args.overlap,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
