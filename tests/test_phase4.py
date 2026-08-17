"""Tests for Phase 4 finalization and inference helpers."""
import json
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
import yaml

from data.normalization import Normalization, save_normalization_stats
from final_inference import run_final_inference
from models.factory import create_model_from_config
from phase4 import Candidate, verify_candidate_integrity, verify_reproducibility
from utils.checkpoint import save_checkpoint


class TestPhase4(unittest.TestCase):
    def _write_tiny_artifacts(self, root: Path):
        config = {
            "seed": 42,
            "data": {"scale": 2},
            "model": {"name": "nafnet_sr", "base_channels": 4, "num_blocks": 1, "scale": 2},
            "runtime": {"amp": False},
        }
        config_path = root / "config.yaml"
        with open(config_path, "w", encoding="utf-8") as handle:
            yaml.safe_dump(config, handle)
        stats = Normalization(
            mean=0.2,
            std=0.3,
            min_val=0.0,
            max_val=1.0,
            percentile_01=0.0,
            percentile_1=0.0,
            percentile_50=0.2,
            percentile_99=1.0,
            percentile_999=1.0,
        )
        stats_path = root / "normalization.json"
        save_normalization_stats(stats, stats_path)
        model = create_model_from_config(config)
        checkpoint_path = root / "best.pt"
        save_checkpoint(
            checkpoint_path=checkpoint_path,
            model=model,
            optimizer=None,
            scheduler=None,
            scaler=None,
            epoch=1,
            global_step=1,
            best_metric=0.0,
            config=config,
            normalization_stats=stats.to_dict(),
            seed=42,
        )
        return config_path, stats_path, checkpoint_path

    def test_candidate_integrity_and_reproducibility(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config_path, stats_path, checkpoint_path = self._write_tiny_artifacts(root)
            candidate = Candidate("candidate_a", "Phase 1", "nafnet_sr", config_path, checkpoint_path, stats_path)
            integrity = verify_candidate_integrity(candidate, "cpu")
            reproducibility = verify_reproducibility(candidate, "cpu")
            self.assertTrue(integrity["valid"])
            self.assertEqual(integrity["shapes"]["128x128"], [1, 1, 256, 256])
            self.assertTrue(reproducibility["deterministic"])

    def test_final_inference_writes_valid_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config_path, stats_path, checkpoint_path = self._write_tiny_artifacts(root)
            input_dir = root / "inputs"
            output_dir = root / "outputs"
            input_dir.mkdir()
            np.save(input_dir / "000000.npy", np.random.rand(8, 8).astype(np.float32))
            original_cwd = Path.cwd()
            try:
                os.chdir(root)
                result = run_final_inference(
                    input_dir=input_dir,
                    output_dir=output_dir,
                    weights=checkpoint_path,
                    config_path=config_path,
                    stats_path=stats_path,
                    device_arg="cpu",
                )
            finally:
                os.chdir(original_cwd)
            self.assertEqual(result["successful_images"], 1)
            output = np.load(output_dir / "000000.npy")
            self.assertEqual(output.shape, (16, 16))
            self.assertTrue(np.isfinite(output).all())


if __name__ == "__main__":
    unittest.main()
