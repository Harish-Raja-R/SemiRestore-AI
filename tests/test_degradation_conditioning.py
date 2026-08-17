"""Tests for optional Phase 2 degradation conditioning."""
import unittest

import torch

from models.degradation_estimator import DegradationEstimator, DegradationPredictionHead
from models.degradation_modulation import FeatureWiseAffineModulation
from models.degradation_conditioned_nafnet_sr import create_degradation_conditioned_nafnet_sr


class TestDegradationConditioning(unittest.TestCase):
    def test_estimator_output_shape(self):
        estimator = DegradationEstimator(in_channels=32, embedding_dim=16)
        features = torch.randn(2, 32, 32, 32)
        embedding = estimator(features)
        self.assertEqual(embedding.shape, (2, 16))
        self.assertTrue(torch.isfinite(embedding).all())

    def test_prediction_head_shape(self):
        head = DegradationPredictionHead(embedding_dim=16, num_targets=5)
        pred = head(torch.randn(3, 16))
        self.assertEqual(pred.shape, (3, 5))

    def test_feature_modulation_shape(self):
        modulation = FeatureWiseAffineModulation(channels=32, embedding_dim=16)
        features = torch.randn(2, 32, 24, 24)
        embedding = torch.randn(2, 16)
        output = modulation(features, embedding)
        self.assertEqual(output.shape, features.shape)
        self.assertTrue(torch.isfinite(output).all())

    def test_conditioned_model_contract(self):
        model = create_degradation_conditioned_nafnet_sr(base_channels=16, num_blocks=2, embedding_dim=8)
        model.eval()
        with torch.inference_mode():
            output = model(torch.randn(1, 1, 128, 128))
        self.assertEqual(output.shape, (1, 1, 256, 256))
        self.assertTrue(torch.isfinite(output).all())


if __name__ == "__main__":
    unittest.main()

