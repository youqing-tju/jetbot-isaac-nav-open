import importlib
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from office_nav.checks import check_fusion_evaluation as checks
from office_nav.checks.check_fusion_evaluation import validate_evaluation_report
from office_nav.fusion import release
from office_nav.fusion.tasks import CONFIG_DIR, load_tasks
from tests.test_fusion_evidence import joint_episode


def _report():
    return {
        "status": "PASS",
        "task_file": "dynamic_validation.json",
        "task_count": 1,
        "test_split_accessed": False,
        "episodes": [
            {
                "task_id": "T0-04",
                "success": False,
                "collision": False,
                "timeout": True,
                "steps": 12,
                "position_error_m": 0.5,
                "heading_error_deg": 3.0,
                "min_clearance_m": 0.2,
            }
        ],
    }


class FusionEvaluationTest(unittest.TestCase):
    def test_joint_report_recomputes_summary_and_requires_bound_canonical_evidence(self):
        read = getattr(checks, "read_joint_validation_report", None)
        self.assertTrue(callable(read))
        from office_nav.fusion.joint_curriculum import task_file_binding

        evidence = importlib.import_module("office_nav.fusion.evidence")
        task_file = CONFIG_DIR / "v1_validation.json"
        tasks = load_tasks(task_file, expected_split="validation")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            checkpoint = {
                "step": 107_520, "stage": "a", "seed": 1, "code_commit": "a" * 40,
                "weight_sha256": "b" * 64, "policy_sha256": "c" * 64, "run_root": str(root),
                "validation_files": {"v1": task_file_binding(task_file)},
            }
            episodes = []
            for task in tasks:
                trace = root / f"{task.id}.jsonl"
                depth = root / f"{task.id}_depth.npz"
                row = self._trace_row() | {
                    "task_id": task.id, "terminated": True, "collision": True, "clearance_m": -0.01,
                    "step_risk": 0.0, "step_pass": 0.0, "nearest_pending_obstacle": "obstacle",
                    "cart_passed": False, "obstacle_passed": False, "cart_pass_step": None, "obstacle_pass_step": None,
                    "collision_contact": False, "collision_cart": False, "collision_obstacle": True, "collision_wall": False,
                }
                trace.write_text(json.dumps(row) + "\n", encoding="utf-8")
                frames = np.ones((4, 120, 160), dtype=np.float32)
                np.savez_compressed(
                    depth, steps=np.array([0, 1, 1, 1]),
                    events=np.array(["start", "near_obstacle", "large_turn", "terminal"]),
                    depth_m=frames, valid_mask=np.ones(frames.shape, dtype=bool),
                )
                episode = joint_episode(
                    task_id=task.id, family=task.family, seed=task.seed, phase=task.phase,
                    position_error_m=1.0, heading_error_deg=np.rad2deg(0.1), episode_time_s=0.1,
                    steps=1, completion_time_s=None, obstacle_passed=False, obstacle_pass_step=None,
                    collision_contact=False, collision_cart=False, collision_obstacle=True,
                    reward_pass=0.0, episode_return=-10.0, trace_file=str(trace), depth_file=str(depth),
                    trace_file_sha256=release.sha256_file(trace), depth_file_sha256=release.sha256_file(depth),
                )
                episodes.append(episode)
            report = {
                **checks.joint_report_identity(task_file, checkpoint),
                "schema_version": 3, "status": "PASS", "test_split_accessed": False,
                "candidate_selection_eligible": True, "depth_ablation": False, "task_count": 3,
                "episodes": episodes, "trace_files": [episode["trace_file"] for episode in episodes],
                "summary": evidence.summarize_evaluation_episodes(episodes),
            }
            path = root / "eval.json"
            release.write_json_atomic(path, report)
            self.assertEqual(read(path, task_file, checkpoint)["summary"]["collision_count"], 3)
            for mismatch in (
                {"summary": report["summary"] | {"success_count": 3}},
                {"episodes": list(reversed(episodes))}, {"depth_ablation": True}, {"test_split_accessed": True},
                {"weight_sha256": "f" * 64}, {"task_file": "v1_validation.json"}, {"code_commit": "x" * 40},
            ):
                with self.subTest(mismatch=list(mismatch)), self.assertRaises(ValueError):
                    release.write_json_atomic(path, report | mismatch)
                    read(path, task_file, checkpoint)
            release.write_json_atomic(path, report)
            Path(episodes[0]["trace_file"]).write_text("", encoding="utf-8")
            with self.assertRaises(ValueError):
                read(path, task_file, checkpoint)

    def _trace_row(self):
        return {
            "task_id": "V1-V01",
            "step": 1,
            "x_m": 0.0,
            "y_m": 0.0,
            "yaw_rad": 0.0,
            "position_error_m": 1.0,
            "heading_error_rad": 0.1,
            "action_left": 0.1,
            "action_right": -0.1,
            "target_left_wheel_rad_s": 0.8,
            "target_right_wheel_rad_s": -0.8,
            "actual_left_wheel_rad_s": 0.7,
            "actual_right_wheel_rad_s": -0.7,
            "clearance_m": 0.3,
            "terminated": False,
            "truncated": False,
            "success": False,
            "collision": False,
            "stopped": False,
        }

    def test_trace_rows_require_complete_finite_behavior_evidence(self):
        if importlib.util.find_spec("office_nav.fusion.evidence") is None:
            self.fail("office_nav.fusion.evidence does not exist")
        evidence = importlib.import_module("office_nav.fusion.evidence")
        evidence.validate_trace_row(self._trace_row())
        missing = self._trace_row()
        del missing["actual_left_wheel_rad_s"]
        with self.assertRaises(ValueError):
            evidence.validate_trace_row(missing)
        invalid = self._trace_row()
        invalid["clearance_m"] = float("nan")
        with self.assertRaises(ValueError):
            evidence.validate_trace_row(invalid)

    def test_joint_trace_pass_event_and_collision_sources_agree(self):
        evidence = importlib.import_module("office_nav.fusion.evidence")
        row = self._trace_row() | {
            "step_risk": -0.05, "step_pass": 5.0, "nearest_pending_obstacle": "obstacle",
            "cart_passed": False, "cart_pass_step": None, "obstacle_passed": True,
            "obstacle_pass_step": 1, "collision_contact": False, "collision_cart": False,
            "collision_obstacle": False, "collision_wall": False,
        }
        self.assertIs(evidence.validate_trace_row(row, joint=True), row)
        for change in ({"step_pass": 0.0}, {"step_risk": -0.25}, {"collision_cart": True}, {"nearest_pending_obstacle": "wall"}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                evidence.validate_trace_row(row | change, joint=True)

    def test_depth_ablation_masks_only_depth_channels(self):
        if importlib.util.find_spec("office_nav.fusion.evidence") is None:
            self.fail("office_nav.fusion.evidence does not exist")
        evidence = importlib.import_module("office_nav.fusion.evidence")
        observation = {
            "depth_history": np.random.default_rng(3).random((1, 4, 2, 2, 3)),
            "lidar_history": np.ones((1, 4, 360)),
        }
        original_lidar = observation["lidar_history"].copy()
        masked = evidence.ablate_depth_observation(observation)
        self.assertTrue(np.all(masked["depth_history"][:, :, 0] == 1.0))
        self.assertTrue(np.all(masked["depth_history"][:, :, 1] == 0.0))
        self.assertTrue(np.array_equal(masked["lidar_history"], original_lidar))
        self.assertFalse(np.all(observation["depth_history"][:, :, 1] == 0.0))

    def test_complete_failed_navigation_episode_is_a_valid_evaluation(self):
        validate_evaluation_report(_report())

    def test_missing_episode_or_test_split_access_is_rejected(self):
        report = _report()
        report["episodes"] = []
        with self.assertRaises(ValueError):
            validate_evaluation_report(report)
        report = _report()
        report["test_split_accessed"] = True
        with self.assertRaises(ValueError):
            validate_evaluation_report(report)


if __name__ == "__main__":
    unittest.main()
