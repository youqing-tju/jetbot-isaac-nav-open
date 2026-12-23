import unittest

import numpy as np

from office_nav.fusion.contract import FusionConfig
from office_nav.fusion import preprocess


class FusionPreprocessTest(unittest.TestCase):
    def test_invalid_depth_is_far_and_masked(self):
        cfg = FusionConfig(image_width=4, image_height=1)
        raw = np.array([[[0.0], [1.0], [np.inf], [12.0]]], dtype=np.float32)
        depth, mask = preprocess.prepare_depth(raw, cfg)
        np.testing.assert_array_equal(mask[0, 0], [0.0, 1.0, 0.0, 1.0])
        self.assertEqual(depth[0, 0, 0], 1.0)
        self.assertEqual(depth[0, 0, 2], 1.0)
        self.assertEqual(depth[0, 0, 3], 1.0)
        self.assertAlmostEqual(float(depth[0, 0, 1]), 0.95 / 11.95, places=6)

    def test_rgb_is_chw_scaled_float(self):
        cfg = FusionConfig(image_width=2, image_height=1)
        raw = np.full((2, 4, 3), 255, dtype=np.uint8)
        rgb = preprocess.prepare_rgb(raw, cfg)
        self.assertEqual(rgb.shape, (3, 1, 2))
        self.assertEqual(rgb.dtype, np.float32)
        np.testing.assert_array_equal(rgb, np.ones_like(rgb))

    def test_lidar_uses_nearest_return_per_bin(self):
        points = np.array(
            [[1.0, 0.0], [2.0, 0.0], [-1.0, 0.0], [0.0, 2.0], [np.nan, 1.0]],
            dtype=np.float32,
        )
        scan = preprocess.bin_lidar_xy(points)
        self.assertEqual(scan.shape, (360,))
        self.assertEqual(scan[180], 1.0)
        self.assertEqual(scan[0], 1.0)
        self.assertEqual(scan[270], 2.0)
        self.assertEqual(scan[90], 12.0)
        self.assertEqual(scan.dtype, np.float32)

    def test_history_reset_is_per_environment(self):
        history = preprocess.ObservationHistory(num_envs=2)
        first = np.stack([np.full(360, 1.0), np.full(360, 2.0)]).astype(np.float32)
        history.reset(first)
        second = np.stack([np.full(360, 3.0), np.full(360, 4.0)]).astype(np.float32)
        history.append(second)
        before = history.normalized().copy()
        history.reset(np.full(360, 5.0, dtype=np.float32), env_ids=[0])
        after = history.normalized()
        np.testing.assert_allclose(
            after[0], np.full((4, 360), 5.0 / 12.0), atol=1e-7, rtol=0
        )
        np.testing.assert_array_equal(after[1], before[1])

    def test_state_has_nine_ordered_values(self):
        state = preprocess.encode_state(
            goal_xy=(1.0, 0.0),
            robot_xy=(0.0, 0.0),
            robot_yaw_rad=0.0,
            goal_yaw_rad=np.pi / 2,
            measured_wheel_rad_s=(8.0, -4.0),
            previous_action_rad_s=(-8.0, 0.0),
        )
        np.testing.assert_allclose(
            state,
            np.array([1.0 / 12.0, 0.0, 1.0, 1.0, 0.0, 1.0, -0.5, -1.0, 0.0]),
            atol=1e-6,
        )


if __name__ == "__main__":
    unittest.main()
