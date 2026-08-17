"""Benchmark restoration models across real and controlled degradation conditions."""
import argparse
import csv
import json
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
import yaml
from torch.cuda.amp import autocast

from data.dataset import create_train_val_split
from data.degradation import SyntheticDegradationConfig, synthetic_degrade
from data.normalization import load_normalization_stats
from metrics.edge_metrics import compute_edge_metrics_batch
from metrics.restoration import calculate_batch_metrics
from models.factory import create_model_from_config
from utils.checkpoint import load_checkpoint


CONDITION_OVERRIDES = {
    "gaussian": {"blur_sigma": 0.0, "speckle_sigma": 0.0, "gaussian_sigma": 0.08, "intensity_gain": 1.0, "intensity_offset": 0.0},
    "speckle": {"blur_sigma": 0.0, "speckle_sigma": 0.25, "gaussian_sigma": 0.0, "intensity_gain": 1.0, "intensity_offset": 0.0},
    "blur_downsample": {"blur_sigma": 1.5, "speckle_sigma": 0.0, "gaussian_sigma": 0.0, "intensity_gain": 1.0, "intensity_offset": 0.0},
    "composite": {"blur_sigma": 1.5, "speckle_sigma": 0.25, "gaussian_sigma": 0.08, "intensity_gain": 1.1, "intensity_offset": 0.03},
}


def parameter_count(model: torch.nn.Module) -> Dict[str, float]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {
        "parameter_count": int(total),
        "trainable_parameter_count": int(trainable),
        "model_size_mb": float(total * 4 / (1024 * 1024)),
    }


def gpu_memory_mb(device: str) -> Optional[float]:
    if device != "cuda":
        return None
    torch.cuda.synchronize()
    return float(torch.cuda.max_memory_allocated() / (1024 * 1024))


def make_input(
    condition: str,
    real_degraded: np.ndarray,
    target: np.ndarray,
    config: SyntheticDegradationConfig,
    rng: np.random.RandomState,
) -> np.ndarray:
    if condition == "real":
        return real_degraded
    if condition not in CONDITION_OVERRIDES:
        raise ValueError(f"Unknown condition: {condition}")
    degraded, _ = synthetic_degrade(target, config, rng, overrides=CONDITION_OVERRIDES[condition])
    return degraded


def evaluate_condition(
    model: torch.nn.Module,
    pairs,
    normalization,
    config: Dict,
    device: str,
    condition: str,
    max_samples: int,
    seed: int,
) -> Dict[str, float]:
    rng = np.random.RandomState(seed)
    deg_config = SyntheticDegradationConfig.from_dict(config.get("synthetic_degradation"), scale=config.get("data", {}).get("scale", 2))
    if not deg_config.enabled:
        deg_config = SyntheticDegradationConfig(enabled=True, scale=config.get("data", {}).get("scale", 2))
    selected_pairs = pairs[:max_samples] if max_samples > 0 else pairs

    predictions: List[np.ndarray] = []
    targets: List[np.ndarray] = []
    latencies: List[float] = []
    model.eval()

    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    for degraded_path, target_path in selected_pairs:
        real_degraded = np.load(degraded_path).astype(np.float32)
        target = np.load(target_path).astype(np.float32)
        degraded = make_input(condition, real_degraded, target, deg_config, rng)
        input_norm = normalization.normalize(degraded)
        x = torch.from_numpy(input_norm).unsqueeze(0).unsqueeze(0).to(device)

        with torch.inference_mode():
            if device == "cuda":
                torch.cuda.synchronize()
            start = time.perf_counter()
            with autocast(enabled=config.get("runtime", {}).get("amp", True) and device == "cuda"):
                output = model(x)
            if device == "cuda":
                torch.cuda.synchronize()
            latencies.append((time.perf_counter() - start) * 1000)

        pred = output.squeeze().detach().cpu().numpy()
        pred = np.clip(normalization.denormalize(pred), 0.0, 1.0)
        predictions.append(pred)
        targets.append(target)

    pred_batch = np.stack(predictions)
    target_batch = np.stack(targets)
    restoration = calculate_batch_metrics(pred_batch, target_batch, data_range=1.0)
    edge = compute_edge_metrics_batch(pred_batch, target_batch)
    row = {
        "condition": condition,
        "PSNR_mean": float(np.mean(restoration["psnr"])),
        "SSIM_mean": float(np.mean(restoration["ssim"])),
        "MAE_mean": float(np.mean(restoration["mae"])),
        "EdgeF1_mean": float(np.mean(edge["edge_f1"])),
        "gradient_similarity": float(np.mean(edge["gradient_similarity"])),
        "inference_time_mean_ms": float(np.mean(latencies)),
        "inference_time_median_ms": float(np.median(latencies)),
        "gpu_memory_mb": gpu_memory_mb(device),
        "num_samples": len(selected_pairs),
    }
    return row


def write_results(rows: List[Dict[str, float]], output_csv: Path, output_json: Path) -> None:
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(output_csv, "w", newline="") as handle:
        fieldnames = list(rows[0].keys()) if rows else []
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    with open(output_json, "w") as handle:
        json.dump(rows, handle, indent=2)


def main(args) -> None:
    with open(args.config, "r") as handle:
        config = yaml.safe_load(handle)
    device = "cuda" if args.device == "auto" and torch.cuda.is_available() else args.device
    if device == "auto":
        device = "cpu"
    normalization = load_normalization_stats(Path(args.stats))
    model = create_model_from_config(config).to(device)
    load_checkpoint(Path(args.weights), model, device=device)

    _, val_pairs = create_train_val_split(
        Path(args.data_root) / "train" / "NoisyLR",
        Path(args.data_root) / "train" / "GT",
        validation_ratio=config.get("data", {}).get("validation_ratio", 0.2),
        seed=config.get("seed", 42),
    )

    param_stats = parameter_count(model)
    rows = []
    for condition in args.conditions:
        row = evaluate_condition(
            model,
            val_pairs,
            normalization,
            config,
            device,
            condition,
            args.max_samples,
            seed=config.get("seed", 42),
        )
        row.update(
            {
                "experiment": args.experiment,
                "model": config.get("model", {}).get("name", "unknown"),
                "augmentation": bool(config.get("synthetic_degradation", {}).get("enabled", False)),
                "degradation_estimation": bool(config.get("degradation_estimation", {}).get("enabled", False)),
                "OOD_PSNR": "unavailable",
                "OOD_SSIM": "unavailable",
                "OOD_EdgeF1": "unavailable",
                "defect_recall": "unavailable",
                "component_recall": "unavailable",
                "component_iou": "unavailable",
                "false_positive_rate": "unavailable",
            }
        )
        row.update(param_stats)
        rows.append(row)

    write_results(rows, Path(args.output_csv), Path(args.output_json))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Benchmark models for Phase 2/3 experiments")
    parser.add_argument("--config", required=True)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--stats", required=True)
    parser.add_argument("--data_root", default="./data")
    parser.add_argument("--experiment", required=True)
    parser.add_argument("--conditions", nargs="+", default=["real", "gaussian", "speckle", "blur_downsample", "composite"])
    parser.add_argument("--max_samples", type=int, default=800)
    parser.add_argument("--output_csv", default="./results/phase2/phase2_results.csv")
    parser.add_argument("--output_json", default="./results/phase2/phase2_results.json")
    parser.add_argument("--device", default="auto")
    main(parser.parse_args())

