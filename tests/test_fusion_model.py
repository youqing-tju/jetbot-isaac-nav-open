import unittest

import torch

from office_nav.fusion.model import FusionFeatureExtractor
from tests.fixtures.fusion_observation import fusion_observation_space, make_fusion_observation


class FusionModelTest(unittest.TestCase):
    def test_temporal_depth_uses_frame_differences_and_backpropagates(self):
        model = FusionFeatureExtractor(fusion_observation_space(), mode="depth")
        self.assertFalse(any("rgb_encoder" in name for name, _ in model.named_parameters()))
        obs = make_fusion_observation(batch_size=2)
        captured = {}

        def capture_gru_input(_module, args, _output):
            captured["input"] = args[0].detach().clone()

        handle = model.depth_temporal.gru.register_forward_hook(capture_gru_input)
        output = model(obs)
        handle.remove()
        depth = obs["depth_history"]
        batch, frames = depth.shape[:2]
        shared = model.depth_temporal.cnn(depth.reshape(-1, 2, 120, 160)).reshape(
            batch, frames, 64
        )
        gru_input = captured["input"]
        torch.testing.assert_close(gru_input[..., :64], shared)
        torch.testing.assert_close(gru_input[:, 0, 64:], torch.zeros_like(shared[:, 0]))
        torch.testing.assert_close(gru_input[:, 1:, 64:], shared[:, 1:] - shared[:, :-1])

        output.sum().backward()
        self.assertIsNotNone(model.depth_temporal.gru)
        for encoder in (model.depth_temporal.cnn, model.depth_temporal.gru):
            self.assertTrue(
                any(
                    parameter.grad is not None
                    and torch.isfinite(parameter.grad).all()
                    and parameter.grad.abs().sum() > 0
                    for parameter in encoder.parameters()
                )
            )
        self.assertEqual(model.depth_temporal.output_features, 64)
        self.assertEqual(model.output[0].in_features, 224)

    def test_lidar_mode_has_no_depth_or_rgb_parameters(self):
        model = FusionFeatureExtractor(fusion_observation_space(), mode="lidar")
        visual = [
            name
            for name, _ in model.named_parameters()
            if "depth" in name or "rgb" in name
        ]
        self.assertEqual(visual, [])
        output = model(make_fusion_observation(batch_size=3))
        self.assertEqual(output.shape, (3, model.features_dim))
        self.assertTrue(torch.isfinite(output).all())


if __name__ == "__main__":
    unittest.main()
