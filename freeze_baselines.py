"""Create immutable baseline references for later phases."""
import argparse
import json
import shutil
from pathlib import Path


def copy_if_present(source: Path, dest: Path) -> bool:
    if not source.exists():
        return False
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, dest)
    return True


def main(project_root: Path) -> None:
    phase1_dir = project_root / "artifacts" / "phase1_baseline"
    baselines_dir = project_root / "artifacts" / "baselines"
    phase1_dir.mkdir(parents=True, exist_ok=True)
    (baselines_dir / "phase1_nafnet_sr").mkdir(parents=True, exist_ok=True)
    (baselines_dir / "phase2_best").mkdir(parents=True, exist_ok=True)

    manifest = {
        "phase1": {
            "checkpoint": copy_if_present(project_root / "runs" / "nafnet_sr" / "checkpoints" / "best.pt", phase1_dir / "nafnet_sr_best.pt"),
            "config": copy_if_present(project_root / "configs" / "nafnet_sr.yaml", phase1_dir / "phase1_config.yaml"),
            "normalization": copy_if_present(project_root / "runs" / "nafnet_sr" / "normalization_stats.json", phase1_dir / "phase1_normalization.json")
            or copy_if_present(project_root / "artifacts" / "normalization_stats.json", phase1_dir / "phase1_normalization.json"),
            "results_csv": copy_if_present(project_root / "results" / "phase1_benchmark.csv", phase1_dir / "phase1_results.csv"),
        },
        "phase2_best": {
            "checkpoint": copy_if_present(project_root / "runs" / "phase2" / "best" / "checkpoints" / "best.pt", baselines_dir / "phase2_best" / "best.pt"),
            "results_json": copy_if_present(project_root / "results" / "phase2" / "phase2_results.json", baselines_dir / "phase2_best" / "phase2_results.json"),
        },
        "notes": [
            "Missing files are reported as false and must not be fabricated.",
            "The Phase 1 checkpoint remains the fallback when present.",
        ],
    }

    copy_if_present(phase1_dir / "nafnet_sr_best.pt", baselines_dir / "phase1_nafnet_sr" / "best.pt")
    copy_if_present(phase1_dir / "phase1_config.yaml", baselines_dir / "phase1_nafnet_sr" / "config.yaml")
    copy_if_present(phase1_dir / "phase1_normalization.json", baselines_dir / "phase1_nafnet_sr" / "normalization.json")
    copy_if_present(phase1_dir / "phase1_results.csv", baselines_dir / "phase1_nafnet_sr" / "results.csv")

    with open(phase1_dir / "baseline_manifest.json", "w") as handle:
        json.dump(manifest, handle, indent=2)
    with open(baselines_dir / "baseline_manifest.json", "w") as handle:
        json.dump(manifest, handle, indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Freeze Phase 1/2 baseline references")
    parser.add_argument("--project_root", default=".", help="Project root")
    args = parser.parse_args()
    main(Path(args.project_root).resolve())

