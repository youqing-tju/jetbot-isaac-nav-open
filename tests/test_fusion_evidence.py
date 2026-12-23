import importlib
import importlib.util
import unittest


def _evidence():
    if importlib.util.find_spec("office_nav.fusion.evidence") is None:
        raise AssertionError("office_nav.fusion.evidence does not exist")
    return importlib.import_module("office_nav.fusion.evidence")


def joint_episode(**updates):
    row = {
        "model_steps": 107_520, "task_id": "C1-V01", "family": "C1", "steps": 20,
        "cart_phase_seconds": 12.757, "obstacle_center_xyz": [0.1, 0.8, 0.05],
        "obstacle_size_xyz": [0.24, 0.28, 0.10], "min_clearance_m": -0.01,
        "actual_linear_mps": 0.02, "actual_angular_rad_s": 0.1,
        "success": False, "collision": True, "timeout": False, "stopped": False,
        "outcome": "collision", "episode_return": -5.0,
        "reward_progress": 0.0, "reward_time": 0.0, "reward_smoothness": 0.0,
        "reward_heading": 0.0, "reward_collision": -10.0, "reward_success": 0.0,
        "reward_risk": 0.0, "reward_pass": 5.0, "cart_passed": False, "cart_pass_step": None,
        "obstacle_passed": True, "obstacle_pass_step": 10,
        "collision_contact": True, "collision_cart": True, "collision_obstacle": False, "collision_wall": False,
    }
    row.update(updates)
    return row


class FusionEvidenceTest(unittest.TestCase):
    def test_joint_actual_return_sources_and_latched_events_are_verified(self):
        validate = _evidence().validate_episode_row
        self.assertEqual(validate(joint_episode(), joint=True)["outcome"], "collision")
        for change in (
            {"episode_return": -4.9}, {"reward_risk": float("nan")}, {"timeout": True},
            {"collision_contact": False, "collision_cart": False},
            {"obstacle_pass_step": 21}, {"cart_passed": True}, {"obstacle_pass_step": 20},
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                validate(joint_episode(**change), joint=True)

    def test_rollout_counts_end_before_slots_restart(self):
        import torch

        from office_nav.fusion import joint_rewards

        meter_type = getattr(joint_rewards, "JointRolloutCounts", None)
        self.assertTrue(callable(meter_type))
        meter = meter_type("cpu")
        meter.record_starts(torch.tensor([0, 1]))
        meter.record_transitions(torch.tensor([0, 1]), torch.tensor([False, True]))
        meter.record_starts(torch.tensor([2]))
        meter.record_transitions(torch.tensor([0, 2]), torch.tensor([True, False]))
        meter.record_starts(torch.tensor([1]))
        for _ in range(2):
            meter.record_transitions(torch.tensor([1, 2]), torch.tensor([False, False]))
        counts = meter.pop()
        self.assertEqual(counts["started"], {"dynamic": 1, "v1": 2, "composite": 1})
        self.assertEqual(counts["completed"], {"dynamic": 1, "v1": 1, "composite": 0})
        self.assertEqual(counts["transitions"], {"dynamic": 2, "v1": 3, "composite": 3})
        self.assertTrue(all(sum(row.values()) == 0 for row in meter.pop().values()))

    @staticmethod
    def _summary(successes, collisions=0, timeouts=0, count=3):
        successes_rows = successes
        return {
            "success_count": successes_rows,
            "collision_count": collisions,
            "timeout_count": timeouts,
            "mean_position_error_m": 0.1,
            "mean_success_completion_time_s": 10.0 if successes else None,
            "min_clearance_m": 0.1,
        }

    def _candidate(self, dynamic=7, v1=3, composite=3):
        return {
            "step": 1_247_232,
            "dynamic": {"task_count": 7, "summary": self._summary(dynamic, count=7)},
            "v1": {"task_count": 3, "summary": self._summary(v1)},
            "composite": {"task_count": 3, "summary": self._summary(composite)},
        }

    def test_stage_pass_requires_exact_v1_and_composite_success(self):
        evidence = _evidence()
        function = getattr(evidence, "v1_stage_pass", None)
        self.assertTrue(callable(function))
        self.assertTrue(function(self._candidate()))
        self.assertFalse(function(self._candidate(v1=2)))
        self.assertFalse(function(self._candidate(composite=2)))
        self.assertFalse(function(self._candidate(dynamic=6)))

    def test_dynamic_ineligible_candidate_is_not_selected(self):
        evidence = _evidence()
        invalid = self._candidate(dynamic=6)
        valid = self._candidate(v1=0, composite=0)
        self.assertIs(evidence.select_v1_candidate([invalid, valid]), valid)

    def test_safe_stop_is_not_navigation_success(self):
        evidence = _evidence()
        self.assertEqual(
            evidence.classify_outcome(False, False, True, True), "safe_stop"
        )
        self.assertEqual(
            evidence.classify_outcome(False, False, True, False), "timeout"
        )
        self.assertEqual(
            evidence.classify_outcome(True, False, False, True), "success"
        )
        self.assertEqual(
            evidence.classify_outcome(False, True, False, False), "collision"
        )

    def test_candidate_must_preserve_all_dynamic_conditions(self):
        evidence = _evidence()
        candidate = {"dynamic": {"success_rate": 6 / 7}, "v1": {"success_rate": 1.0}}
        with self.assertRaisesRegex(ValueError, "dynamic retention"):
            evidence.select_v1_candidate([candidate])


if __name__ == "__main__":
    unittest.main()
