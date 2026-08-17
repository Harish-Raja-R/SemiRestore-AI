"""Tests for Phase 2 synthetic degradation."""
import unittest

import numpy as np

from data.degradation import Range, SyntheticDegradationConfig, synthetic_degrade


class TestSyntheticDegradation(unittest.TestCase):
    def test_output_shape_and_finite_values(self):
        rng = np.random.RandomState(42)
        target = rng.rand(256, 256).astype(np.float32)
        config = SyntheticDegradationConfig(enabled=True, scale=2)
        degraded, params = synthetic_degrade(target, config, rng)

        self.assertEqual(degraded.shape, (128, 128))
        self.assertTrue(np.isfinite(degraded).all())
        self.assertIn("speckle_sigma", params)
        self.assertIn("gaussian_sigma", params)
        self.assertIn("blur_sigma", params)

    def test_configurable_ranges_are_respected(self):
        rng = np.random.RandomState(0)
        target = np.ones((64, 64), dtype=np.float32) * 0.5
        config = SyntheticDegradationConfig(
            enabled=True,
            speckle_sigma=Range(0.2, 0.2),
            gaussian_sigma=Range(0.05, 0.05),
            blur_sigma=Range(1.0, 1.0),
            intensity_gain=Range(1.1, 1.1),
            intensity_offset=Range(-0.02, -0.02),
        )
        _, params = synthetic_degrade(target, config, rng)
        self.assertAlmostEqual(params["speckle_sigma"], 0.2)
        self.assertAlmostEqual(params["gaussian_sigma"], 0.05)
        self.assertAlmostEqual(params["blur_sigma"], 1.0)
        self.assertAlmostEqual(params["intensity_gain"], 1.1)
        self.assertAlmostEqual(params["intensity_offset"], -0.02)

    def test_preserves_out_of_range_values(self):
        rng = np.random.RandomState(1)
        target = np.ones((64, 64), dtype=np.float32)
        config = SyntheticDegradationConfig(
            enabled=True,
            speckle_sigma=Range(0.0, 0.0),
            gaussian_sigma=Range(0.0, 0.0),
            blur_sigma=Range(0.0, 0.0),
            intensity_gain=Range(1.5, 1.5),
            intensity_offset=Range(0.25, 0.25),
        )
        degraded, _ = synthetic_degrade(target, config, rng)
        self.assertGreater(float(degraded.max()), 1.0)


if __name__ == "__main__":
    unittest.main()

