import unittest

import torch


class JointRewardTest(unittest.TestCase):
    def setUp(self):
        from office_nav.fusion import joint_rewards

        self.helpers = joint_rewards

    def test_risk_is_capped_and_requires_finite_history_of_same_obstacle(self):
        clearances = torch.tensor([
            [-0.01, -0.02], [0.05, float("inf")], [0.03, 0.05],
            [0.05, 0.05], [0.05, float("nan")], [0.4, 0.3],
        ])
        previous = torch.tensor([
            [0.10, 0.10], [0.01, float("inf")], [0.1, 0.1],
            [0.05, 0.1], [float("inf"), 0.1], [0.5, 0.5],
        ])
        eligible = torch.tensor([[1, 1], [1, 0], [0, 1], [1, 0], [1, 1], [1, 1]]).bool()
        valid = torch.tensor([[1, 1], [1, 0], [1, 0], [1, 1], [1, 1], [1, 1]]).bool()
        actual = self.helpers.risk_penalty(
            clearances, previous, eligible, valid, step_dt=0.1, max_forward_mps=0.268
        )
        torch.testing.assert_close(actual, torch.tensor([-0.20, 0.0, 0.0, 0.0, 0.0, 0.0]))

    def test_configurable_risk_penalizes_closing_only_inside_range(self):
        current = torch.tensor([[.325], [.65], [.20], [.30], [.15]])
        previous = torch.tensor([[.3518], [.6768], [.20], [.29], [.30]])
        active = torch.tensor([[True], [True], [True], [True], [False]])
        actual = self.helpers.risk_penalty(
            current, previous, active, active, step_dt=.1, max_forward_mps=.268,
            weight=.35, range_m=.65,
        )
        torch.testing.assert_close(actual, torch.tensor([-.175, 0., 0., 0., 0.]))

    def test_pass_requires_robot_motion_clearance_and_no_collision(self):
        before = torch.tensor([[0.4, 0.7], [0.6, 0.7], [0.4, 0.5], [0.4, 0.6], [0.4, 0.5]])
        after = torch.tensor([[0.6, 0.9], [0.6, 0.6], [0.6, 0.79], [0.6, 0.9], [0.6, 0.9]])
        threshold = torch.tensor([[0.6, 0.8]]).expand_as(before)
        eligible = torch.tensor([[1, 1], [1, 1], [0, 1], [1, 1], [1, 1]]).bool()
        passed = torch.tensor([[0, 0], [0, 1], [0, 0], [1, 0], [0, 0]]).bool()
        collision = torch.tensor([False, False, False, False, True])
        actual = self.helpers.crossed_for_pass(before, after, threshold, eligible, passed, collision)
        torch.testing.assert_close(actual, torch.tensor([[1, 1], [0, 0], [0, 0], [0, 1], [0, 0]]).bool())

    def test_box_projection_uses_support_along_diagonal(self):
        axis, edge = self.helpers.box_pass_projection(
            torch.tensor([[1.0, 2.0]]), torch.tensor([[4.0, 6.0]]),
            torch.tensor([[2.0, 3.0]]), torch.tensor([[0.4, 0.6]]),
        )
        torch.testing.assert_close(axis, torch.tensor([[0.6, 0.8]]))
        torch.testing.assert_close(edge, torch.tensor([1.76]))
