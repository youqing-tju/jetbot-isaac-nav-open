import unittest

from office_nav.fusion.contract import (
    ActionContract,
    FusionConfig,
    SuccessConfig,
    evaluate_success,
    limit_wheel_action,
    wheel_to_body,
)


class FusionContractTest(unittest.TestCase):
    def test_signed_wheel_action(self):
        v, omega = wheel_to_body(-2.0, 2.0, ActionContract())
        self.assertAlmostEqual(v, 0.0)
        self.assertAlmostEqual(omega, 4.0 * 0.0335 / 0.0934)

    def test_forward_and_reverse_have_expected_signs(self):
        contract = ActionContract()
        forward = wheel_to_body(2.0, 2.0, contract)
        reverse = wheel_to_body(-2.0, -2.0, contract)
        self.assertGreater(forward[0], 0.0)
        self.assertLess(reverse[0], 0.0)
        self.assertAlmostEqual(forward[0], -reverse[0])
        self.assertEqual(forward[1], 0.0)
        self.assertEqual(reverse[1], 0.0)

    def test_success_requires_exact_pose_and_hold(self):
        cfg = SuccessConfig(position_m=0.03, yaw_deg=2.0, hold_s=0.5)
        sample = dict(
            position_error_m=0.02,
            yaw_error_deg=1.0,
            linear_mps=0.0,
            angular_rad_s=0.0,
            hold_s=0.5,
        )
        self.assertTrue(evaluate_success(sample, cfg))
        sample["position_error_m"] = 0.031
        self.assertFalse(evaluate_success(sample, cfg))
        sample["position_error_m"] = 0.02
        sample["hold_s"] = 0.49
        self.assertFalse(evaluate_success(sample, cfg))

    def test_success_rejects_each_unstable_or_misaligned_state(self):
        cfg = SuccessConfig()
        sample = dict(
            position_error_m=0.03,
            yaw_error_deg=2.0,
            linear_mps=0.0,
            angular_rad_s=0.0,
            hold_s=0.5,
        )
        self.assertTrue(evaluate_success(sample, cfg))
        for key, value in (
            ("yaw_error_deg", 2.01),
            ("linear_mps", 0.011),
            ("linear_mps", -0.011),
            ("angular_rad_s", 0.021),
            ("angular_rad_s", -0.021),
        ):
            with self.subTest(key=key, value=value):
                candidate = dict(sample)
                candidate[key] = value
                self.assertFalse(evaluate_success(candidate, cfg))

    def test_fusion_shape_contract_is_frozen(self):
        cfg = FusionConfig()
        self.assertEqual((cfg.image_width, cfg.image_height), (160, 120))
        self.assertEqual((cfg.depth_min_m, cfg.depth_max_m), (0.05, 12.0))
        self.assertEqual((cfg.lidar_bins, cfg.lidar_history), (360, 4))

    def test_reverse_body_speed_is_limited_without_changing_curvature(self):
        left, right = limit_wheel_action(-6.0, -4.0, ActionContract())
        old_v, old_w = wheel_to_body(-6.0, -4.0, ActionContract())
        new_v, new_w = wheel_to_body(left, right, ActionContract())
        self.assertAlmostEqual(new_v, -0.15)
        self.assertAlmostEqual(old_v / old_w, new_v / new_w)

    def test_reverse_straight_speed_and_forward_speed(self):
        left, right = limit_wheel_action(-8.0, -8.0, ActionContract())
        self.assertAlmostEqual(left, right)
        self.assertAlmostEqual(wheel_to_body(left, right, ActionContract())[0], -0.15)
        forward = limit_wheel_action(8.0, 8.0, ActionContract())
        self.assertEqual(forward, (8.0, 8.0))


if __name__ == "__main__":
    unittest.main()
