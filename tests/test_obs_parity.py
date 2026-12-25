"""Training (rl/rewards.py) vs deployment (jetbot_rl_controller/observation.py)
observation construction parity test: the copied implementations must not drift.
"""

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "rl"))
sys.path.insert(0, str(ROOT / "ros2_ws/src/jetbot_rl_controller"))

import rewards  # noqa: E402
from jetbot_rl_controller import observation  # noqa: E402


class TestObsParity(unittest.TestCase):
    def test_downsample_identical(self):
        rng = np.random.default_rng(0)
        scan = rng.uniform(0.1, 8.0, 360)
        np.testing.assert_allclose(
            rewards.downsample_scan(scan), observation.downsample_scan(scan), atol=1e-6
        )

    def test_observation_identical(self):
        rng = np.random.default_rng(1)
        scan = rng.uniform(0.1, 8.0, 360)
        for _ in range(20):
            robot = rng.uniform(-3, 3, 2)
            goal = rng.uniform(-3, 3, 2)
            yaw = rng.uniform(-np.pi, np.pi)
            a = rewards.build_observation(scan, robot, yaw, goal, 0.1, -0.2)
            b = observation.build_observation(scan, robot, yaw, goal, 0.1, -0.2)
            np.testing.assert_allclose(a, b, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
