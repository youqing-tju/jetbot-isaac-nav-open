import unittest

from office_nav.fusion.rewards import step_reward


class FusionRewardTest(unittest.TestCase):
    def setUp(self):
        self.common = dict(
            prev_distance=2.0,
            distance=2.0,
            collision=False,
            success=False,
            near_goal=False,
            heading_error_rad=0.0,
        )

    def test_reverse_action_uses_body_velocity(self):
        forward = step_reward(previous_action=(2.0, 2.0), action=(2.0, 2.0), **self.common)
        reverse = step_reward(previous_action=(-2.0, -2.0), action=(-2.0, -2.0), **self.common)
        self.assertAlmostEqual(forward, reverse)

    def test_progress_and_time_terms_without_low_speed_penalty(self):
        common = dict(self.common, prev_distance=2.0, distance=1.9)
        reward = step_reward(previous_action=(2.0, 2.0), action=(2.0, 2.0), **common)
        self.assertAlmostEqual(reward, 0.5 - 0.02)

    def test_waiting_has_only_time_cost(self):
        reward = step_reward(previous_action=(0.0, 0.0), action=(0.0, 0.0), **self.common)
        self.assertAlmostEqual(reward, -0.02)

    def test_near_goal_has_no_low_speed_penalty_but_has_heading_cost(self):
        common = dict(self.common, near_goal=True, heading_error_rad=0.5)
        reward = step_reward(previous_action=(2.0, 2.0), action=(2.0, 2.0), **common)
        self.assertAlmostEqual(reward, -0.02 - 0.1 * 0.5)

    def test_collision_has_priority_over_success(self):
        common = dict(self.common, collision=True, success=True, near_goal=True)
        reward = step_reward(previous_action=(2.0, 2.0), action=(2.0, 2.0), **common)
        self.assertAlmostEqual(reward, -0.02 - 10.0)

    def test_success_bonus_requires_exact_terminal_state(self):
        common = dict(self.common, success=True, near_goal=True)
        reward = step_reward(previous_action=(2.0, 2.0), action=(2.0, 2.0), **common)
        self.assertAlmostEqual(reward, -0.02 + 20.0)


if __name__ == "__main__":
    unittest.main()
