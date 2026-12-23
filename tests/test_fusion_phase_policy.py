from pathlib import Path
import tempfile
import unittest

from gymnasium import Env
from gymnasium.spaces import Box
import numpy as np
from stable_baselines3 import PPO
import torch

from office_nav.fusion.model import FusionFeatureExtractor
from tests.fixtures.fusion_observation import fusion_observation_space, make_fusion_observation


class FusionEnv(Env):
    observation_space = fusion_observation_space()
    observation_space.spaces['state'] = Box(-1.0, 1.0, (10,), dtype=np.float32)
    action_space = Box(-1.0, 1.0, (2,), dtype=np.float32)


class GoalPhasePolicyTest(unittest.TestCase):
    def test_standard_ppo_reload_preserves_each_source_on_mixed_goal_types(self):
        from office_nav.fusion.phase_policy import combine_goal_phases

        def source(seed):
            return PPO(
                "MultiInputPolicy", FusionEnv(), device="cpu", seed=seed, n_steps=4, batch_size=4,
                policy_kwargs={"features_extractor_class": FusionFeatureExtractor, "net_arch": [12, 8],
                               "ortho_init": False},
            )

        route, final = source(4), source(5)
        for name in ("lidar_encoder", "depth_temporal"):
            getattr(final.policy.features_extractor, name).load_state_dict(
                getattr(route.policy.features_extractor, name).state_dict()
            )
        observations = make_fusion_observation(batch_size=4)
        observations["state"] = torch.cat((observations["state"], torch.tensor([[0.0], [1.0], [1.0], [0.0]])), dim=1)
        inputs = {name: value.numpy() for name, value in observations.items()}
        with torch.inference_mode():
            route_mean = route.policy.get_distribution(observations).distribution.mean
            terminal_mean = final.policy.get_distribution(observations).distribution.mean
            route_value = route.policy.predict_values(observations)
            terminal_value = final.policy.predict_values(observations)
        is_final = observations["state"][:, -1:].bool()
        expected = torch.where(is_final, terminal_mean, route_mean)
        fallback = torch.where(is_final, terminal_value, route_value)
        self.assertFalse(torch.equal(route_mean, terminal_mean))

        combined = combine_goal_phases(route, final)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "combined.zip"
            combined.save(path)
            restored = PPO.load(path, device="cpu")
        with torch.inference_mode():
            distribution = restored.policy.get_distribution(observations)
            torch.testing.assert_close(distribution.distribution.mean, expected, rtol=0, atol=0)
            torch.testing.assert_close(restored.policy.predict_values(observations), fallback, rtol=0, atol=0)
        predicted, _ = restored.predict(inputs, deterministic=True)
        np.testing.assert_array_equal(predicted, expected.clamp(-1, 1).numpy())

        with torch.no_grad():
            final.policy.features_extractor.lidar_encoder[1].bias[0] += 1.0
        with self.assertRaisesRegex(ValueError, "sensor"):
            combine_goal_phases(route, final)
