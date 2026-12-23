import math
import unittest
from importlib.util import find_spec

import numpy as np

from office_nav.fusion.policy_io import FusionPolicyInput, wheel_targets_from_action


class FusionDeploymentIOTest(unittest.TestCase):
    def test_live_frames_share_the_training_state_and_history_order(self):
        inputs = FusionPolicyInput()
        depth = np.full((120, 160, 1), 2.0, dtype=np.float32)
        depth[0, 0, 0] = np.inf
        state = dict(
            robot_xy=(0.0, 0.0),
            robot_yaw_rad=math.pi / 2,
            goal_xy=(0.0, 3.0),
            goal_yaw_rad=math.pi,
            measured_wheel_rad_s=(2.0, -4.0),
            previous_wheel_rad_s=(-6.0, 8.0),
        )
        first = inputs.observe(depth, [[2.0, 0.0]], **state)
        np.testing.assert_allclose(first["state"][0], [0.25, 0, 1, 1, 0, 0.25, -0.5, -0.75, 1], atol=1e-6)
        np.testing.assert_allclose(first["lidar_history"][0, :, 180], 2.0 / 12.0)
        np.testing.assert_array_equal(first["depth_history"][0, :, :, 0, 0], [[1, 0]] * 4)

        second_depth = np.full((120, 160), 4.0, dtype=np.float32)
        second = inputs.observe(second_depth, [[4.0, 0.0]], **state)
        np.testing.assert_allclose(second["lidar_history"][0, :, 180], [2 / 12] * 3 + [4 / 12])
        np.testing.assert_allclose(second["depth_history"][0, :, 0, 1, 1], (np.array([2, 2, 2, 4]) - 0.05) / 11.95)
        np.testing.assert_array_equal(second["depth_history"][0, :, 1, 0, 0], [0, 0, 0, 1])

    def test_missing_depth_and_nonfinite_wheel_feedback_fail_before_inference(self):
        inputs = FusionPolicyInput()
        state = dict(
            robot_xy=(0.0, 0.0),
            robot_yaw_rad=0.0,
            goal_xy=(0.0, 1.0),
            goal_yaw_rad=0.0,
            measured_wheel_rad_s=(0.0, 0.0),
            previous_wheel_rad_s=(0.0, 0.0),
        )
        with self.assertRaisesRegex(ValueError, "depth"):
            inputs.observe(np.full((120, 160), np.inf), [[2.0, 0.0]], **state)
        state["measured_wheel_rad_s"] = (np.inf, 0.0)
        with self.assertRaisesRegex(ValueError, "state"):
            inputs.observe(np.ones((120, 160)), [[2.0, 0.0]], **state)

    def test_normalized_policy_action_scales_in_left_right_order_and_checks_finite_first(self):
        np.testing.assert_allclose(wheel_targets_from_action([[0.25, -0.5]]), [2.0, -4.0])
        np.testing.assert_allclose(wheel_targets_from_action([-1.0, -1.0]), [-0.15 / 0.0335] * 2)
        with self.assertRaisesRegex(ValueError, "policy action"):
            wheel_targets_from_action([np.inf, 0.0])


@unittest.skipUnless(find_spec("pxr"), "Requires OpenUSD")
class FusionCameraMountTest(unittest.TestCase):
    def test_policy_camera_follows_the_chassis_with_original_optics(self):
        from pxr import Gf, Usd, UsdGeom

        from rgbd_stage.camera_mount import mount_fusion_camera

        stage = Usd.Stage.CreateInMemory()
        chassis = UsdGeom.Xform.Define(stage, "/World/jetbot/chassis")
        chassis_pose = chassis.AddTranslateOp()
        chassis_pose.Set(Gf.Vec3d(1.0, 2.0, 0.04))
        source = UsdGeom.Camera.Define(stage, "/World/jetbot/front_rgb")
        source.GetFocalLengthAttr().Set(16.0)
        source.GetHorizontalApertureAttr().Set(20.955)
        source_pose = Gf.Matrix4d(1)
        source_pose.SetRotate(Gf.Rotation(Gf.Vec3d(1, 0, 0), -5))
        source_pose.SetTranslateOnly(Gf.Vec3d(0.09, 0.0, 0.13))
        source.MakeMatrixXform().Set(source_pose)

        with Usd.EditContext(stage, stage.GetSessionLayer()):
            path = mount_fusion_camera(stage, str(source.GetPath()), str(chassis.GetPath()))
        camera = UsdGeom.Camera.Get(stage, path)
        self.assertEqual(camera.GetFocalLengthAttr().Get(), source.GetFocalLengthAttr().Get())
        self.assertEqual(camera.GetHorizontalApertureAttr().Get(), source.GetHorizontalApertureAttr().Get())
        self.assertEqual(camera.GetLocalTransformation().ExtractRotation(), source_pose.ExtractRotation())
        first = camera.ComputeLocalToWorldTransform(Usd.TimeCode.Default()).ExtractTranslation()
        chassis_pose.Set(Gf.Vec3d(2.0, 2.5, 0.04))
        second = camera.ComputeLocalToWorldTransform(Usd.TimeCode.Default()).ExtractTranslation()
        np.testing.assert_allclose(first, [1.09, 2.0, 0.25])
        np.testing.assert_allclose(second - first, [1.0, 0.5, 0.0])
