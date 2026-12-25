"""rl/rewards.py unit tests: run locally without Isaac Sim / ROS2.

Run: python -m unittest discover tests -v (repository root)
"""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "rl"))

from rewards import (  # noqa: E402
    RewardConfig,
    build_observation,
    compute_step_reward,
    downsample_scan,
    relative_goal,
)


class TestStepReward(unittest.TestCase):
    def test_progress_positive_when_approaching(self):
        r, c = compute_step_reward(2.0, 1.5, False, False, 0.0, 0.0, 5.0)
        self.assertGreater(c["progress"], 0)
        self.assertGreater(r, 0)

    def test_progress_negative_when_receding(self):
        _, c = compute_step_reward(1.5, 2.0, False, False, 0.0, 0.0, 5.0)
        self.assertLess(c["progress"], 0)

    def test_goal_bonus_dominates(self):
        r, c = compute_step_reward(0.3, 0.1, False, True, 0.0, 0.0, 5.0)
        self.assertEqual(c["goal"], RewardConfig().goal_bonus)
        self.assertGreater(r, RewardConfig().goal_bonus - 1.0)

    def test_collision_penalty(self):
        _, c = compute_step_reward(2.0, 2.0, True, False, 0.0, 0.0, 0.1)
        self.assertEqual(c["collision"], -RewardConfig().collision_penalty)

    def test_danger_only_within_threshold(self):
        cfg = RewardConfig()
        _, near = compute_step_reward(2.0, 2.0, False, False, 0.0, 0.0, cfg.danger_dist - 0.1)
        _, far = compute_step_reward(2.0, 2.0, False, False, 0.0, 0.0, cfg.danger_dist + 0.1)
        self.assertLess(near["danger"], 0)
        self.assertEqual(far["danger"], 0.0)

    def test_smoothness_zero_when_omega_constant(self):
        _, c = compute_step_reward(2.0, 2.0, False, False, 1.0, 1.0, 5.0)
        self.assertEqual(c["smooth"], 0.0)


class TestRelativeGoal(unittest.TestCase):
    def test_goal_ahead(self):
        dist, bearing = relative_goal(np.array([0.0, 0.0]), 0.0, np.array([1.0, 0.0]))
        self.assertAlmostEqual(dist, 1.0)
        self.assertAlmostEqual(bearing, 0.0)

    def test_goal_left(self):
        _, bearing = relative_goal(np.array([0.0, 0.0]), 0.0, np.array([0.0, 1.0]))
        self.assertAlmostEqual(bearing, np.pi / 2)

    def test_bearing_normalized(self):
        _, bearing = relative_goal(np.array([0.0, 0.0]), np.pi, np.array([1.0, 0.0]))
        self.assertAlmostEqual(abs(bearing), np.pi)


class TestDownsampleScan(unittest.TestCase):
    def test_shape_and_range(self):
        scan = np.random.uniform(0.1, 8.0, 360)
        out = downsample_scan(scan)
        self.assertEqual(out.shape, (64,))
        self.assertTrue((out >= 0).all() and (out <= 1).all())

    def test_min_pooling_keeps_obstacle(self):
        scan = np.full(360, 8.0)
        scan[100] = 0.2  # Single narrow obstacle
        out = downsample_scan(scan)
        self.assertAlmostEqual(float(out.min()), 0.2 / 8.0, places=5)

    def test_build_observation_dim(self):
        obs = build_observation(np.full(360, 4.0), np.array([0.0, 0.0]), 0.0,
                                np.array([1.0, 0.0]), 0.1, 0.0)
        self.assertEqual(obs.shape, (69,))
        self.assertEqual(obs.dtype, np.float32)


if __name__ == "__main__":
    unittest.main()
