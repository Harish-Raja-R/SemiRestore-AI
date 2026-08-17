"""Tests for Phase 3 modular architecture."""
import unittest

import torch

from models.phase3.adaptive_restoration import AdaptiveRestorationSR
from models.phase3.channel_statistics import ChannelStatisticsBranch
from models.phase3.feature_fusion import FeatureFusion
from models.phase3.local_branch import LocalBranch
from models.phase3.multiscale import MultiScaleBranch
from models.phase3.window_attention import WindowAttentionBranch, window_partition, window_reverse


class TestPhase3Components(unittest.TestCase):
    def test_local_branch_shape(self):
        branch = LocalBranch(channels=16, num_blocks=2)
        x = torch.randn(2, 16, 32, 32)
        y = branch(x)
        self.assertEqual(y.shape, x.shape)

    def test_window_partition_reverse(self):
        x = torch.randn(2, 8, 16, 24)
        windows = window_partition(x, window_size=8)
        restored = window_reverse(windows, window_size=8, batch_size=2, height=16, width=24)
        self.assertEqual(restored.shape, x.shape)
        self.assertTrue(torch.allclose(restored, x))

    def test_window_attention_arbitrary_valid_dimensions(self):
        branch = WindowAttentionBranch(channels=16, window_size=8, num_heads=4)
        x = torch.randn(1, 16, 30, 34)
        y = branch(x)
        self.assertEqual(y.shape, x.shape)
        self.assertTrue(torch.isfinite(y).all())

    def test_channel_statistics_shape(self):
        branch = ChannelStatisticsBranch(channels=16, embedding_dim=8)
        x = torch.randn(2, 16, 20, 20)
        y = branch(x)
        self.assertEqual(y.shape, x.shape)

    def test_multiscale_shape(self):
        branch = MultiScaleBranch(channels=16, levels=2)
        x = torch.randn(2, 16, 31, 33)
        y = branch(x)
        self.assertEqual(y.shape, x.shape)

    def test_feature_fusion_shape(self):
        fusion = FeatureFusion(channels=16, num_inputs=3)
        x = torch.randn(2, 16, 12, 12)
        y = fusion([x, x, x])
        self.assertEqual(y.shape, x.shape)

    def test_full_model_contract_128(self):
        model = AdaptiveRestorationSR(
            base_channels=16,
            num_blocks=2,
            local_branch=True,
            window_attention=True,
            channel_statistics=True,
            multiscale=True,
            attention_heads=4,
            window_size=8,
        )
        model.eval()
        with torch.inference_mode():
            output = model(torch.randn(1, 1, 128, 128))
        self.assertEqual(output.shape, (1, 1, 256, 256))
        self.assertTrue(torch.isfinite(output).all())

    def test_full_model_contract_256(self):
        model = AdaptiveRestorationSR(base_channels=8, num_blocks=1, local_branch=True)
        model.eval()
        with torch.inference_mode():
            output = model(torch.randn(1, 1, 256, 256))
        self.assertEqual(output.shape, (1, 1, 512, 512))
        self.assertTrue(torch.isfinite(output).all())


if __name__ == "__main__":
    unittest.main()

