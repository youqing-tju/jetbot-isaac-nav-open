import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from office_nav.fusion.contract import FusionConfig
from office_nav.fusion.depth_history import DepthHistory
from office_nav.fusion import preprocess as np_impl
from office_nav.fusion import torch_preprocess as th_impl


class FusionPreprocessParityTest(unittest.TestCase):
    def test_real_rgbd_sample_parity(self):
        root = Path(__file__).resolve().parents[1] / "rgbd_stage/samples/reset_01"
        rgb = np.asarray(Image.open(root / "rgb.png"))
        depth = np.load(root / "depth.npy", allow_pickle=False)
        points = np.load(root / "lidar.npz")["points"][:, :2]
        np_rgb = np_impl.prepare_rgb(rgb)
        th_rgb = th_impl.prepare_rgb(torch.from_numpy(rgb.copy()))
        np_depth, np_mask = np_impl.prepare_depth(depth)
        th_depth, th_mask = th_impl.prepare_depth(torch.from_numpy(depth))
        np_lidar = np_impl.bin_lidar_xy(points)
        th_lidar = th_impl.bin_lidar_xy(torch.from_numpy(points))
        np.testing.assert_allclose(np_rgb, th_rgb.numpy(), atol=1e-6)
        np.testing.assert_allclose(np_depth, th_depth.numpy(), atol=1e-6)
        np.testing.assert_array_equal(np_mask, th_mask.numpy())
        np.testing.assert_allclose(np_lidar, th_lidar.numpy(), atol=1e-6)
        for value in (np_rgb, np_depth, np_mask, np_lidar):
            self.assertTrue(np.isfinite(value).all())

    def test_depth_and_lidar_parity(self):
        depth = np.array([[[0.0], [1.0], [np.inf], [12.0]]], dtype=np.float32)
        cfg = FusionConfig(image_width=4, image_height=1)
        np_depth, np_mask = np_impl.prepare_depth(depth, cfg)
        th_depth, th_mask = th_impl.prepare_depth(torch.from_numpy(depth), cfg)
        np.testing.assert_allclose(np_depth, th_depth.numpy(), atol=1e-6)
        np.testing.assert_array_equal(np_mask, th_mask.numpy())

        points = np.array([[1.0, 0.0], [-1.0, 0.0], [0.0, 2.0]], dtype=np.float32)
        np.testing.assert_allclose(
            np_impl.bin_lidar_xy(points),
            th_impl.bin_lidar_xy(torch.from_numpy(points)).numpy(),
            atol=1e-6,
        )

    def test_batched_rgb_and_depth_resize_parity(self):
        rng = np.random.default_rng(7)
        cfg = FusionConfig(image_width=5, image_height=3)
        rgb = rng.integers(0, 256, size=(2, 8, 12, 3), dtype=np.uint8)
        np.testing.assert_allclose(
            np_impl.prepare_rgb(rgb, cfg),
            th_impl.prepare_rgb(torch.from_numpy(rgb), cfg).numpy(),
            atol=1e-6,
        )
        depth = rng.uniform(0.05, 12.0, size=(2, 4, 6, 1)).astype(np.float32)
        depth[0, 0, 0, 0] = np.nan
        depth[1, 1, 1, 0] = np.inf
        expected, expected_mask = np_impl.prepare_depth(depth, cfg)
        actual, actual_mask = th_impl.prepare_depth(torch.from_numpy(depth), cfg)
        np.testing.assert_allclose(expected, actual.numpy(), atol=1e-6)
        np.testing.assert_array_equal(expected_mask, actual_mask.numpy())

    def test_batched_lidar_and_state_parity(self):
        rng = np.random.default_rng(11)
        points = rng.normal(size=(2, 20, 2)).astype(np.float32)
        points[0, 0] = np.nan
        points[1, 1] = np.inf
        np.testing.assert_allclose(
            np_impl.bin_lidar_xy(points),
            th_impl.bin_lidar_xy(torch.from_numpy(points)).numpy(),
            atol=1e-6,
        )
        args = dict(
            goal_xy=np.array([[1.0, 2.0], [-1.0, 0.5]], dtype=np.float32),
            robot_xy=np.array([[0.2, 0.1], [-0.3, 0.4]], dtype=np.float32),
            robot_yaw_rad=np.array([0.1, -0.5], dtype=np.float32),
            goal_yaw_rad=np.array([1.0, -1.0], dtype=np.float32),
            measured_wheel_rad_s=np.array([[2.0, 3.0], [-2.0, 2.0]], dtype=np.float32),
            previous_action_rad_s=np.array([[1.0, 1.0], [0.0, 4.0]], dtype=np.float32),
        )
        np.testing.assert_allclose(
            np_impl.encode_state(**args),
            th_impl.encode_state(**{key: torch.from_numpy(value) for key, value in args.items()}).numpy(),
            atol=1e-6,
        )

    def test_torch_history_matches_numpy(self):
        scans = np.arange(2 * 4 * 360, dtype=np.float32).reshape(2, 4, 360) % 12.0
        np_history = np_impl.ObservationHistory(num_envs=2)
        th_history = th_impl.TorchObservationHistory(num_envs=2)
        np_history.reset(scans[:, 0])
        th_history.reset(torch.from_numpy(scans[:, 0]))
        for index in range(1, 4):
            np_history.append(scans[:, index])
            th_history.append(torch.from_numpy(scans[:, index]))
        np.testing.assert_allclose(np_history.normalized(), th_history.normalized().numpy(), atol=1e-6)

    def test_reverse_action_limit_parity(self):
        from office_nav.fusion.contract import ActionContract, limit_wheel_action

        actions = np.array([[-8.0, -8.0], [-6.0, -4.0], [8.0, 8.0], [-8.0, 8.0]])
        expected = np.array(
            [limit_wheel_action(left, right, ActionContract()) for left, right in actions]
        )
        actual = th_impl.limit_wheel_action(
            torch.from_numpy(actions[:, 0]), torch.from_numpy(actions[:, 1]), ActionContract()
        )
        np.testing.assert_allclose(expected, np.stack(actual, axis=-1), atol=1e-6)

    def test_depth_history_matches_numpy_and_resets_per_env(self):
        np_history = DepthHistory(num_envs=2)
        th_history = th_impl.TorchDepthHistory(num_envs=2)
        first = np.zeros((2, 480, 640, 1), dtype=np.float32)
        first[1] = 2.0
        np_history.reset(first)
        th_history.reset(torch.from_numpy(first))
        np.testing.assert_allclose(
            np_history.observation(), th_history.observation().numpy(), atol=1e-6
        )
        self.assertEqual(np_history.observation().shape, (2, 4, 2, 120, 160))

        second = np.full((2, 480, 640, 1), 4.0, dtype=np.float32)
        np_history.append(second)
        th_history.append(torch.from_numpy(second))
        np.testing.assert_allclose(
            np_history.observation(), th_history.observation().numpy(), atol=1e-6
        )
        self.assertEqual(float(np_history.observation()[0, 0, 1, 0, 0]), 0.0)
        self.assertEqual(float(np_history.observation()[0, -1, 1, 0, 0]), 1.0)
        self.assertGreater(float(np_history.observation()[0, -1, 0, 0, 0]), 0.0)

        reset = np.ones((1, 480, 640, 1), dtype=np.float32)
        unchanged = th_history.observation()[1].clone()
        np_history.reset(reset, env_ids=[0])
        th_history.reset(torch.from_numpy(reset), env_ids=[0])
        np.testing.assert_allclose(
            np_history.observation(), th_history.observation().numpy(), atol=1e-6
        )
        np.testing.assert_allclose(th_history.observation()[1].numpy(), unchanged.numpy())
        expected_reset = (1.0 - 0.05) / (12.0 - 0.05)
        np.testing.assert_allclose(
            np_history.observation()[0, :, 0],
            np.full((4, 120, 160), expected_reset, dtype=np.float32),
            atol=1e-6,
        )
        self.assertTrue(np.isfinite(np_history.observation()).all())

    def test_offline_sample_repeats_first_depth_frame_without_policy_rgb(self):
        from office_nav.fusion.infer_example import observation_from_sample

        root = Path(__file__).resolve().parents[1] / "rgbd_stage/samples/reset_01"
        observation = observation_from_sample(root)
        self.assertEqual(
            set(observation), {"depth_history", "lidar_history", "state"}
        )
        self.assertEqual(observation["depth_history"].shape, (1, 4, 2, 120, 160))
        for frame in observation["depth_history"][0, 1:]:
            np.testing.assert_array_equal(frame, observation["depth_history"][0, 0])


if __name__ == "__main__":
    unittest.main()
