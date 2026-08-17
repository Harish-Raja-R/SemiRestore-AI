"""Analyze real paired-image degradation characteristics for Phase 2."""
import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List

import numpy as np

from data.degradation import image_degradation_statistics, downsample_mean


def create_pair_split(degraded_dir: Path, target_dir: Path, validation_ratio: float, seed: int):
    degraded_files = sorted(degraded_dir.glob("*.npy"))
    pairs = []
    for degraded_file in degraded_files:
        target_file = target_dir / degraded_file.name
        if target_file.exists():
            pairs.append((degraded_file, target_file))
    if not pairs:
        raise ValueError(f"No paired .npy files found in {degraded_dir} and {target_dir}")
    rng = np.random.RandomState(seed)
    indices = np.arange(len(pairs))
    rng.shuffle(indices)
    split_idx = int(len(pairs) * (1.0 - validation_ratio))
    val_indices = sorted(indices[split_idx:])
    return [pairs[index] for index in val_indices]


def summarize(rows: List[Dict[str, float]]) -> Dict[str, Dict[str, float]]:
    keys = rows[0].keys() if rows else []
    summary = {}
    for key in keys:
        values = np.array([row[key] for row in rows], dtype=np.float64)
        summary[key] = {
            "mean": float(np.mean(values)),
            "median": float(np.median(values)),
            "std": float(np.std(values)),
            "min": float(np.min(values)),
            "max": float(np.max(values)),
        }
    return summary


def write_csv(path: Path, rows: List[Dict[str, float]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def save_visual_example(path: Path, degraded: np.ndarray, target: np.ndarray, residual: np.ndarray) -> None:
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    target_lr = downsample_mean(target, scale=2)
    fig, axes = plt.subplots(1, 4, figsize=(10, 3))
    for axis in axes:
        axis.axis("off")
    axes[0].imshow(degraded, cmap="gray")
    axes[0].set_title("Input")
    axes[1].imshow(target_lr, cmap="gray")
    axes[1].set_title("GT down")
    axes[2].imshow(residual, cmap="magma")
    axes[2].set_title("Residual")
    axes[3].imshow(np.abs(np.gradient(degraded)[0]) + np.abs(np.gradient(degraded)[1]), cmap="gray")
    axes[3].set_title("High freq")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def inspect_degradation_labels(data_root: Path) -> Dict[str, object]:
    metadata_files = sorted(data_root.glob("**/*.json")) + sorted(data_root.glob("**/*.csv"))
    label_keywords = ("speckle", "gaussian", "noise", "blur", "degradation", "severity", "scale", "wafer", "lot", "source")
    candidates = []
    for file_path in metadata_files:
        name = file_path.name.lower()
        if any(keyword in name for keyword in label_keywords):
            candidates.append(str(file_path))
    return {
        "real_degradation_labels_found": bool(candidates),
        "metadata_candidates": candidates,
        "decision": (
            "candidate metadata files require human/data-dictionary validation"
            if candidates
            else "no defensible real degradation label metadata found in the dataset tree"
        ),
    }


def main(data_root: Path, output_dir: Path, validation_ratio: float, seed: int, max_samples: int) -> None:
    degraded_dir = data_root / "train" / "NoisyLR"
    target_dir = data_root / "train" / "GT"
    val_pairs = create_pair_split(degraded_dir, target_dir, validation_ratio=validation_ratio, seed=seed)
    pairs = val_pairs[:max_samples] if max_samples > 0 else val_pairs

    rows = []
    examples_dir = output_dir / "examples"
    for index, (degraded_path, target_path) in enumerate(pairs):
        degraded = np.load(degraded_path).astype(np.float32)
        target = np.load(target_path).astype(np.float32)
        stats = image_degradation_statistics(degraded, target, scale=2)
        stats["filename"] = degraded_path.name
        rows.append(stats)
        if index < 8:
            residual = degraded - downsample_mean(target, scale=2)
            save_visual_example(examples_dir / f"{degraded_path.stem}.png", degraded, target, residual)

    output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(output_dir / "degradation_statistics.csv", rows)
    report = {
        "num_samples": len(rows),
        "split": "validation",
        "degradation_label_inspection": inspect_degradation_labels(data_root),
        "summary": summarize([{k: v for k, v in row.items() if k != "filename"} for row in rows]),
    }
    with open(output_dir / "degradation_analysis.json", "w") as handle:
        json.dump(report, handle, indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Analyze Phase 2 degradation characteristics")
    parser.add_argument("--data_root", default="./data", help="Dataset root")
    parser.add_argument("--output_dir", default="./results/phase2/degradation_analysis", help="Output directory")
    parser.add_argument("--validation_ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max_samples", type=int, default=800, help="0 means all validation samples")
    args = parser.parse_args()
    main(Path(args.data_root), Path(args.output_dir), args.validation_ratio, args.seed, args.max_samples)
