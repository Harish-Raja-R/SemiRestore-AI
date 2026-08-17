"""Freeze evaluated phase checkpoints into the standard roadmap layout."""
import argparse
import json
import shutil
from pathlib import Path
from typing import Dict, Optional

from phase4 import sha256_file


PHASE_LAYOUT = {
    1: ("checkpoints/phase1", "PHASE_1_BEST.pt"),
    2: ("checkpoints/phase2", "PHASE_2_BEST.pt"),
    3: ("checkpoints/phase3", "PHASE_3_BEST.pt"),
}


def copy_if_present(source: Optional[Path], destination: Path) -> Optional[str]:
    if source is None:
        return None
    if not source.exists():
        raise FileNotFoundError(f"Source not found: {source}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)
    return str(destination)


def freeze_checkpoint(
    phase: int,
    checkpoint: Path,
    config: Optional[Path] = None,
    normalization: Optional[Path] = None,
    metrics: Optional[Path] = None,
    decision: str = "best_validated",
) -> Dict:
    if phase not in PHASE_LAYOUT:
        raise ValueError("phase must be one of: 1, 2, 3")
    phase_dir, checkpoint_name = PHASE_LAYOUT[phase]
    output_dir = Path(phase_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    frozen_checkpoint = output_dir / checkpoint_name
    copy_if_present(checkpoint, frozen_checkpoint)
    copied_config = copy_if_present(config, output_dir / "config.yaml") if config else None
    copied_normalization = copy_if_present(normalization, output_dir / "normalization.json") if normalization else None
    copied_metrics = copy_if_present(metrics, output_dir / "metrics.csv") if metrics else None

    manifest = {
        "phase": phase,
        "checkpoint": str(frozen_checkpoint),
        "checkpoint_sha256": sha256_file(frozen_checkpoint),
        "source_checkpoint": str(checkpoint),
        "config": copied_config,
        "normalization": copied_normalization,
        "metrics": copied_metrics,
        "decision": decision,
        "note": "Frozen from an existing trained/evaluated checkpoint. This script does not train or fabricate model quality.",
    }
    with open(output_dir / "manifest.json", "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)
    return manifest


def create_empty_layout() -> None:
    for phase, (phase_dir, checkpoint_name) in PHASE_LAYOUT.items():
        output_dir = Path(phase_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        readme = output_dir / "README.md"
        if not readme.exists():
            readme.write_text(
                f"# Phase {phase} Checkpoint\n\n"
                f"Expected frozen checkpoint: `{checkpoint_name}`\n\n"
                "Do not place random or untrained weights here. Freeze only a trained, evaluated checkpoint using:\n\n"
                "```bash\n"
                f"python freeze_phase_checkpoint.py --phase {phase} --checkpoint <trained_best.pt> --config <config.yaml> --normalization <normalization.json>\n"
                "```\n",
                encoding="utf-8",
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="Freeze a validated phase checkpoint into checkpoints/phaseN.")
    parser.add_argument("--phase", type=int, choices=[1, 2, 3], help="Phase number to freeze")
    parser.add_argument("--checkpoint", type=Path, help="Source trained checkpoint")
    parser.add_argument("--config", type=Path, default=None, help="Source config YAML")
    parser.add_argument("--normalization", type=Path, default=None, help="Source normalization JSON")
    parser.add_argument("--metrics", type=Path, default=None, help="Optional source metrics CSV")
    parser.add_argument("--decision", default="best_validated", help="Decision label recorded in manifest")
    parser.add_argument("--init_layout", action="store_true", help="Create empty checkpoint directories and README files")
    args = parser.parse_args()

    if args.init_layout:
        create_empty_layout()
        print(json.dumps({"created_layout": list(PHASE_LAYOUT.values())}, indent=2))
        return

    if args.phase is None or args.checkpoint is None:
        parser.error("--phase and --checkpoint are required unless --init_layout is used")
    manifest = freeze_checkpoint(args.phase, args.checkpoint, args.config, args.normalization, args.metrics, args.decision)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
