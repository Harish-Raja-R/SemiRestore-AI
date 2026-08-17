"""Phase 4 final validation, model selection, and optimization utilities."""
import argparse
import csv
import hashlib
import json
import os
import platform
import shutil
import statistics
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import torch
import yaml

from data.dataset import create_train_val_split
from data.normalization import Normalization, load_normalization_stats
from metrics.edge_metrics import compute_edge_metrics_batch, sobel_edges
from metrics.restoration import calculate_batch_metrics, compute_summary_statistics
from models.factory import create_model_from_config
from utils.checkpoint import load_checkpoint
from utils.image_io import load_npy_image, save_npy_image


NA = "N/A"
PHASE4_DIR = Path("results/phase4")
FINAL_CANDIDATE_COLUMNS = [
    "model",
    "phase",
    "checkpoint",
    "PSNR_mean",
    "PSNR_std",
    "SSIM_mean",
    "SSIM_std",
    "MAE_mean",
    "EdgeF1_mean",
    "gradient_similarity",
    "OOD_PSNR",
    "OOD_SSIM",
    "OOD_EdgeF1",
    "defect_recall",
    "component_recall",
    "component_iou",
    "false_positive_rate",
    "parameter_count",
    "model_size_mb",
    "latency_mean_ms",
    "latency_median_ms",
    "gpu_memory_mb",
]


@dataclass
class Candidate:
    """A final-selection candidate from Phase 1, 2, or 3."""

    key: str
    phase: str
    model_name: str
    config_path: Path
    checkpoint_path: Path
    normalization_path: Optional[Path]


def load_yaml(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)


def write_csv(path: Path, rows: List[Dict[str, Any]], columns: List[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({column: row.get(column, NA) for column in columns})


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def candidate_search_specs() -> List[Tuple[str, str, str, List[str], List[str]]]:
    return [
        (
            "candidate_a",
            "Phase 1",
            "NAFNet-SR",
            ["checkpoints/phase1/config.yaml", "configs/nafnet_sr.yaml", "artifacts/phase1_baseline/phase1_config.yaml", "artifacts/baselines/phase1_nafnet_sr/config.yaml"],
            ["checkpoints/phase1/PHASE_1_BEST.pt", "artifacts/phase1_baseline/nafnet_sr_best.pt", "runs/nafnet_sr/checkpoints/best.pt", "artifacts/baselines/phase1_nafnet_sr/best.pt"],
        ),
        (
            "candidate_b",
            "Phase 2",
            "Best Phase 2",
            ["checkpoints/phase2/config.yaml", "configs/phase2/degradation_aware.yaml", "configs/phase2/nafnet_augmented.yaml"],
            ["checkpoints/phase2/PHASE_2_BEST.pt", "runs/phase2/checkpoints/best.pt", "artifacts/phase2/best.pt", "results/phase2/best.pt"],
        ),
        (
            "candidate_c",
            "Phase 3",
            "Best Phase 3",
            ["checkpoints/phase3/config.yaml", "configs/phase3/e4_multiscale.yaml", "configs/phase3/e3_channel.yaml", "configs/phase3/e2_attention.yaml", "configs/phase3/e1_local.yaml", "configs/phase3/e0_baseline.yaml"],
            ["checkpoints/phase3/PHASE_3_BEST.pt", "runs/phase3/checkpoints/best.pt", "artifacts/phase3/best.pt", "results/phase3/best.pt"],
        ),
    ]


def first_existing(paths: Iterable[str]) -> Optional[Path]:
    for path in paths:
        candidate = Path(path)
        if candidate.exists():
            return candidate
    return None


def discover_normalization_path(candidate: Candidate) -> Optional[Path]:
    choices = [
        candidate.checkpoint_path.with_name("normalization.json"),
        candidate.checkpoint_path.parent / "normalization_stats.json",
        Path("artifacts/normalization_stats.json"),
        Path("artifacts/phase1_baseline/normalization_stats.json"),
        Path("artifacts/baselines/phase1_nafnet_sr/normalization.json"),
    ]
    for path in choices:
        if path.exists():
            return path
    return candidate.normalization_path


def discover_candidates() -> Tuple[List[Candidate], List[str]]:
    candidates: List[Candidate] = []
    warnings: List[str] = []
    for key, phase, fallback_name, config_paths, checkpoint_paths in candidate_search_specs():
        config_path = first_existing(config_paths)
        checkpoint_path = first_existing(checkpoint_paths)
        if config_path is None:
            warnings.append(f"{phase}: no config found in expected paths.")
            continue
        config = load_yaml(config_path)
        model_name = config.get("model", {}).get("name", fallback_name)
        if checkpoint_path is None:
            warnings.append(f"{phase}: no trained checkpoint found; candidate cannot be verified or selected.")
            checkpoint_path = Path(checkpoint_paths[0])
        candidates.append(
            Candidate(
                key=key,
                phase=phase,
                model_name=model_name,
                config_path=config_path,
                checkpoint_path=checkpoint_path,
                normalization_path=None,
            )
        )
    return candidates, warnings


def extract_model_state(checkpoint_path: Path) -> Dict[str, torch.Tensor]:
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    if isinstance(checkpoint, dict) and "model_state" in checkpoint:
        return checkpoint["model_state"]
    if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        return checkpoint["state_dict"]
    if isinstance(checkpoint, dict) and all(torch.is_tensor(value) for value in checkpoint.values()):
        return checkpoint
    raise ValueError(f"Unsupported checkpoint format: {checkpoint_path}")


def load_candidate_model(candidate: Candidate, device: str) -> Tuple[torch.nn.Module, Dict[str, Any], Dict[str, Any]]:
    config = load_yaml(candidate.config_path)
    model = create_model_from_config(config).to(device)
    metadata = load_checkpoint(candidate.checkpoint_path, model, device=device)
    model.eval()
    return model, config, metadata


def parameter_count(model: torch.nn.Module) -> int:
    return int(sum(param.numel() for param in model.parameters()))


def model_size_mb(path: Path) -> float:
    return round(path.stat().st_size / (1024 * 1024), 3)


def tensor_output(model: torch.nn.Module, tensor: torch.Tensor, precision: str = "fp32") -> torch.Tensor:
    with torch.inference_mode():
        if precision == "amp" and tensor.device.type == "cuda":
            with torch.autocast(device_type="cuda"):
                return model(tensor)
        return model(tensor)


def verify_candidate_integrity(candidate: Candidate, device: str) -> Dict[str, Any]:
    result: Dict[str, Any] = {
        "candidate": candidate.key,
        "phase": candidate.phase,
        "model": candidate.model_name,
        "checkpoint": str(candidate.checkpoint_path),
        "config": str(candidate.config_path),
        "loads": False,
        "valid": False,
        "errors": [],
        "shapes": {},
    }
    if not candidate.checkpoint_path.exists():
        result["errors"].append("Checkpoint file is missing.")
        return result

    try:
        model, _config, metadata = load_candidate_model(candidate, device)
        result["loads"] = True
        result["parameter_count"] = parameter_count(model)
        result["metadata_seed"] = metadata.get("seed", NA)
        for size in (128, 256):
            x = torch.randn(1, 1, size, size, device=device)
            y = tensor_output(model, x)
            expected_shape = (1, 1, size * 2, size * 2)
            actual_shape = tuple(y.shape)
            result["shapes"][f"{size}x{size}"] = list(actual_shape)
            if actual_shape != expected_shape:
                result["errors"].append(f"{size}x{size}: expected {expected_shape}, got {actual_shape}.")
            if not torch.isfinite(y).all():
                result["errors"].append(f"{size}x{size}: output contains NaN or Inf.")
    except Exception as exc:
        result["errors"].append(str(exc))

    result["valid"] = result["loads"] and not result["errors"]
    return result


def verify_reproducibility(candidate: Candidate, device: str) -> Dict[str, Any]:
    result: Dict[str, Any] = {
        "candidate": candidate.key,
        "phase": candidate.phase,
        "deterministic": False,
        "max_abs_diff": NA,
        "mean_abs_diff": NA,
        "relative_diff": NA,
        "error": NA,
    }
    if not candidate.checkpoint_path.exists():
        result["error"] = "Checkpoint file is missing."
        return result
    try:
        torch.manual_seed(123)
        model, _config, _metadata = load_candidate_model(candidate, device)
        x = torch.randn(1, 1, 128, 128, device=device)
        y1 = tensor_output(model, x).detach().cpu()
        y2 = tensor_output(model, x).detach().cpu()
        diff = (y1 - y2).abs()
        max_abs = float(diff.max().item())
        mean_abs = float(diff.mean().item())
        denom = float(y1.abs().mean().item()) + 1e-12
        result.update(
            {
                "deterministic": max_abs <= 1e-6,
                "max_abs_diff": max_abs,
                "mean_abs_diff": mean_abs,
                "relative_diff": mean_abs / denom,
                "error": NA,
            }
        )
    except Exception as exc:
        result["error"] = str(exc)
    return result


def validation_pairs_from_config(config: Dict[str, Any]) -> List[Tuple[Path, Path]]:
    data_config = config.get("data", {})
    val_dir = Path(data_config.get("val_dir", "./data/val"))
    input_subdir = data_config.get("input_subdir", "NoisyLR")
    target_subdir = data_config.get("target_subdir", "GT")
    val_input = val_dir / input_subdir
    val_target = val_dir / target_subdir
    if val_input.exists() and val_target.exists():
        return [(path, val_target / path.name) for path in sorted(val_input.glob("*.npy")) if (val_target / path.name).exists()]

    train_dir = Path(data_config.get("train_dir", "./data/train"))
    train_input = train_dir / input_subdir
    train_target = train_dir / target_subdir
    if train_input.exists() and train_target.exists():
        _train, val = create_train_val_split(
            train_input,
            train_target,
            validation_ratio=float(data_config.get("validation_ratio", 0.2)),
            seed=int(config.get("seed", 42)),
        )
        return val
    return []


def run_prediction(
    model: torch.nn.Module,
    image: np.ndarray,
    normalization: Normalization,
    device: str,
    precision: str = "fp32",
) -> Tuple[np.ndarray, float]:
    input_norm = normalization.normalize(image.astype(np.float32))
    tensor = torch.from_numpy(input_norm).unsqueeze(0).unsqueeze(0).to(device)
    if device == "cuda":
        torch.cuda.synchronize()
    start = time.perf_counter()
    output = tensor_output(model, tensor, precision=precision)
    if device == "cuda":
        torch.cuda.synchronize()
    latency_ms = (time.perf_counter() - start) * 1000
    output_np = output.squeeze().detach().cpu().numpy()
    return np.clip(normalization.denormalize(output_np), 0.0, 1.0), latency_ms


def evaluate_candidate(candidate: Candidate, device: str, max_images: Optional[int] = None) -> Dict[str, Any]:
    row = {column: NA for column in FINAL_CANDIDATE_COLUMNS}
    row.update({"model": candidate.model_name, "phase": candidate.phase, "checkpoint": str(candidate.checkpoint_path)})
    if not candidate.checkpoint_path.exists():
        row["selection_notes"] = "Checkpoint unavailable."
        return row

    try:
        model, config, metadata = load_candidate_model(candidate, device)
        row["parameter_count"] = parameter_count(model)
        row["model_size_mb"] = model_size_mb(candidate.checkpoint_path)
        norm_path = discover_normalization_path(candidate)
        if norm_path and norm_path.exists():
            normalization = load_normalization_stats(norm_path)
        elif metadata.get("normalization_stats"):
            normalization = Normalization.from_dict(metadata["normalization_stats"])
        else:
            row["selection_notes"] = "Normalization statistics unavailable."
            return row

        pairs = validation_pairs_from_config(config)
        if max_images:
            pairs = pairs[:max_images]
        if not pairs:
            row["selection_notes"] = "Validation data unavailable."
            return row

        predictions: List[np.ndarray] = []
        targets: List[np.ndarray] = []
        latencies: List[float] = []
        for degraded_path, target_path in pairs:
            degraded = load_npy_image(degraded_path)
            target = load_npy_image(target_path)
            prediction, latency_ms = run_prediction(model, degraded, normalization, device)
            predictions.append(prediction)
            targets.append(target)
            latencies.append(latency_ms)

        preds = np.stack(predictions)
        tgts = np.stack(targets)
        restoration = calculate_batch_metrics(preds, tgts)
        edge = compute_edge_metrics_batch(preds, tgts)
        row.update(
            {
                "PSNR_mean": compute_summary_statistics(restoration["psnr"])["mean"],
                "PSNR_std": compute_summary_statistics(restoration["psnr"])["std"],
                "SSIM_mean": compute_summary_statistics(restoration["ssim"])["mean"],
                "SSIM_std": compute_summary_statistics(restoration["ssim"])["std"],
                "MAE_mean": compute_summary_statistics(restoration["mae"])["mean"],
                "EdgeF1_mean": compute_summary_statistics(edge["edge_f1"])["mean"],
                "gradient_similarity": compute_summary_statistics(edge["gradient_similarity"])["mean"],
                "latency_mean_ms": float(np.mean(latencies)),
                "latency_median_ms": float(np.median(latencies)),
            }
        )
        if device == "cuda":
            row["gpu_memory_mb"] = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 3)
    except Exception as exc:
        row["selection_notes"] = str(exc)
    return row


def rank_candidates(rows: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    measured = [row for row in rows if isinstance(row.get("EdgeF1_mean"), (int, float)) and isinstance(row.get("PSNR_mean"), (int, float))]
    if not measured:
        return None
    return sorted(
        measured,
        key=lambda row: (
            float(row.get("EdgeF1_mean", 0.0)),
            float(row.get("gradient_similarity", 0.0)),
            float(row.get("SSIM_mean", 0.0)),
            float(row.get("PSNR_mean", 0.0)),
            -float(row.get("latency_mean_ms", 1e12)),
        ),
        reverse=True,
    )[0]


def collect_candidate_artifacts(candidates: List[Candidate]) -> None:
    out_dir = Path("artifacts/final_candidates")
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = []
    for candidate in candidates:
        entry = {
            "key": candidate.key,
            "phase": candidate.phase,
            "model": candidate.model_name,
            "config": str(candidate.config_path),
            "checkpoint": str(candidate.checkpoint_path),
            "checkpoint_exists": candidate.checkpoint_path.exists(),
        }
        candidate_dir = out_dir / candidate.key
        candidate_dir.mkdir(parents=True, exist_ok=True)
        if candidate.config_path.exists():
            shutil.copy2(candidate.config_path, candidate_dir / "config.yaml")
        if candidate.checkpoint_path.exists():
            entry["checkpoint_sha256"] = sha256_file(candidate.checkpoint_path)
        manifest.append(entry)
    write_json(out_dir / "manifest.json", {"candidates": manifest})


def freeze_final_model(selected: Optional[Dict[str, Any]], candidates: List[Candidate], runtime: str) -> Optional[Path]:
    if selected is None:
        return None
    selected_candidate = next((candidate for candidate in candidates if candidate.phase == selected["phase"]), None)
    if selected_candidate is None or not selected_candidate.checkpoint_path.exists():
        return None
    final_dir = Path("artifacts/final_model")
    final_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(selected_candidate.checkpoint_path, final_dir / "best.pt")
    shutil.copy2(selected_candidate.config_path, final_dir / "config.yaml")
    norm_path = discover_normalization_path(selected_candidate)
    if norm_path and norm_path.exists():
        shutil.copy2(norm_path, final_dir / "normalization.json")
    model_info = {
        "model_name": selected_candidate.model_name,
        "source_phase": selected_candidate.phase,
        "checkpoint_hash_sha256": sha256_file(final_dir / "best.pt"),
        "validation_metrics": selected,
        "selected_runtime": runtime,
        "hardware": environment_info(),
    }
    write_json(final_dir / "model_info.json", model_info)
    (final_dir / "README.md").write_text(
        "# Final Model\n\n"
        f"Model: {selected_candidate.model_name}\n\n"
        f"Source phase: {selected_candidate.phase}\n\n"
        f"Runtime: {runtime}\n\n"
        "Use `final_inference.py` with `best.pt`, `config.yaml`, and `normalization.json`.\n",
        encoding="utf-8",
    )
    return final_dir


def environment_info() -> Dict[str, Any]:
    info = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "pytorch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda,
    }
    if torch.cuda.is_available():
        info["gpu"] = torch.cuda.get_device_name(0)
    return info


def validate_outputs(input_dir: Path, output_dir: Path, csv_path: Path, scale: int = 2) -> Dict[str, Any]:
    rows = []
    for input_path in sorted(input_dir.glob("*.npy")):
        output_path = output_dir / input_path.name
        row: Dict[str, Any] = {"filename": input_path.name, "valid": False}
        try:
            input_img = load_npy_image(input_path)
            output_img = load_npy_image(output_path)
            row.update(
                {
                    "input_height": input_img.shape[0],
                    "input_width": input_img.shape[1],
                    "output_height": output_img.shape[0],
                    "output_width": output_img.shape[1],
                    "channels": 1 if output_img.ndim == 2 else output_img.shape[0],
                    "dtype": str(output_img.dtype),
                    "min": float(np.min(output_img)),
                    "max": float(np.max(output_img)),
                    "mean": float(np.mean(output_img)),
                    "std": float(np.std(output_img)),
                    "valid": output_img.shape == (input_img.shape[0] * scale, input_img.shape[1] * scale)
                    and np.isfinite(output_img).all(),
                }
            )
        except Exception as exc:
            row["error"] = str(exc)
        rows.append(row)
    write_csv(
        csv_path,
        rows,
        ["filename", "input_height", "input_width", "output_height", "output_width", "channels", "dtype", "min", "max", "mean", "std", "valid", "error"],
    )
    return {"num_outputs": len(rows), "valid_outputs": sum(1 for row in rows if row.get("valid") is True)}


def write_final_report(
    candidates: List[Candidate],
    warnings: List[str],
    integrity: List[Dict[str, Any]],
    reproducibility: List[Dict[str, Any]],
    candidate_rows: List[Dict[str, Any]],
    selected: Optional[Dict[str, Any]],
    final_dir: Optional[Path],
) -> None:
    PHASE4_DIR.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Final Model Report",
        "",
        "## Project Objective",
        "",
        "Select the strongest validated restoration model without introducing a new architecture.",
        "",
        "## Candidate Comparison",
        "",
    ]
    if warnings:
        lines.extend(["### Limitations", ""])
        lines.extend(f"- {warning}" for warning in warnings)
        lines.append("- Formal OOD validation unavailable because the dataset does not provide independent source/structure metadata.")
        lines.append("- Formal defect metrics are unavailable unless valid defect annotations are provided.")
        lines.append("")
    lines.extend(["| Candidate | Phase | Model | Checkpoint | Status |", "| --- | --- | --- | --- | --- |"])
    for candidate in candidates:
        status = "available" if candidate.checkpoint_path.exists() else "missing checkpoint"
        lines.append(f"| {candidate.key} | {candidate.phase} | {candidate.model_name} | `{candidate.checkpoint_path}` | {status} |")
    lines.extend(["", "## Integrity Verification", ""])
    for item in integrity:
        lines.append(f"- {item['phase']} `{item['model']}`: valid={item['valid']}; errors={item['errors'] or 'none'}")
    lines.extend(["", "## Reproducibility Verification", ""])
    for item in reproducibility:
        lines.append(
            f"- {item['phase']}: deterministic={item['deterministic']}; "
            f"max_abs_diff={item['max_abs_diff']}; mean_abs_diff={item['mean_abs_diff']}; error={item['error']}"
        )
    lines.extend(["", "## Final Model Decision Statement", ""])
    if selected is None:
        lines.extend(
            [
                "FINAL MODEL: Not selected",
                "",
                "SOURCE PHASE: N/A",
                "",
                "FINAL RUNTIME: N/A",
                "",
                "REASON: No candidate has sufficient verified checkpoint and validation evidence in this workspace. No metrics were fabricated.",
                "",
                "FALLBACK MODEL: Phase 1 NAFNet-SR",
            ]
        )
    else:
        lines.extend(
            [
                f"FINAL MODEL: {selected['model']}",
                "",
                f"SOURCE PHASE: {selected['phase']}",
                "",
                "FINAL RUNTIME: PyTorch FP32",
                "",
                "REASON: Selected by defect-preservation proxy priority: Edge-F1, gradient similarity, SSIM, PSNR, then latency.",
                "",
                "FALLBACK MODEL: Phase 1 NAFNet-SR",
                "",
                f"Final artifact: `{final_dir}`",
            ]
        )
    lines.extend(
        [
            "",
            "## Reproducibility Information",
            "",
            "```json",
            json.dumps(environment_info(), indent=2),
            "```",
            "",
            "## Exact Commands",
            "",
            "```bash",
            "python phase4.py --device auto",
            "python final_inference.py --input_dir ./data/Test_NoisyLR --output_dir ./outputs/final --weights ./artifacts/final_model/best.pt --config ./artifacts/final_model/config.yaml --stats ./artifacts/final_model/normalization.json",
            "```",
        ]
    )
    (PHASE4_DIR / "FINAL_MODEL_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_phase4(device_arg: str, max_images: Optional[int] = None) -> Dict[str, Any]:
    if device_arg == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = device_arg
    PHASE4_DIR.mkdir(parents=True, exist_ok=True)
    candidates, warnings = discover_candidates()
    collect_candidate_artifacts(candidates)
    integrity = [verify_candidate_integrity(candidate, device) for candidate in candidates]
    reproducibility = [verify_reproducibility(candidate, device) for candidate in candidates]
    rows = [evaluate_candidate(candidate, device, max_images=max_images) for candidate in candidates]
    selected = rank_candidates(rows)
    final_dir = freeze_final_model(selected, candidates, runtime="PyTorch FP32")

    write_csv(PHASE4_DIR / "final_candidates.csv", rows, FINAL_CANDIDATE_COLUMNS)
    write_csv(PHASE4_DIR / "final_benchmark.csv", rows, FINAL_CANDIDATE_COLUMNS)
    summary_rows = []
    for metric in ["PSNR", "SSIM", "MAE", "Edge-F1", "OOD performance", "Defect recall where available", "Latency", "Memory", "Parameters"]:
        summary_rows.append({"Metric": metric, "Phase 1": NA, "Phase 2": NA, "Phase 3": NA, "Final": NA})
    write_csv(PHASE4_DIR / "FINAL_SUMMARY.csv", summary_rows, ["Metric", "Phase 1", "Phase 2", "Phase 3", "Final"])
    write_json(PHASE4_DIR / "candidate_integrity.json", {"checks": integrity})
    write_json(PHASE4_DIR / "reproducibility.json", {"checks": reproducibility})
    write_json(PHASE4_DIR / "environment.json", environment_info())
    write_final_report(candidates, warnings, integrity, reproducibility, rows, selected, final_dir)
    (PHASE4_DIR / "failure_cases").mkdir(parents=True, exist_ok=True)
    return {"selected": selected, "warnings": warnings, "final_dir": str(final_dir) if final_dir else None}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 4 final validation and model selection.")
    parser.add_argument("--device", default="auto", help="Device: auto, cpu, or cuda")
    parser.add_argument("--max_images", type=int, default=None, help="Optional cap for validation images during smoke runs")
    args = parser.parse_args()
    result = run_phase4(device_arg=args.device, max_images=args.max_images)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
