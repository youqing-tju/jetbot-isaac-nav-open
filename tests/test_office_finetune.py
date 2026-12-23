import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from office_nav.fusion.contract import SuccessConfig, evaluate_success
from office_nav.fusion.rewards import RewardWeights, approach_penalty, step_reward
from office_nav.fusion.tasks import load_tasks


ROOT = Path(__file__).resolve().parents[1]


class OfficeFineTuneTest(unittest.TestCase):
    def test_still_robot_passes_despite_physx_linear_velocity_floor(self):
        from rgbd_stage.office_arrival import measure_arrival

        cfg = SuccessConfig()
        goal = (1.18, -10.56)
        yaw = math.radians(89.0)
        previous = None
        for step in range(6):
            sample = {
                "xy": (goal[0], goal[1] + step * 0.00007), "yaw_rad": yaw,
                "linear_mps": 0.013, "angular_rad_s": 0.003,
            }
            measure_arrival(sample, previous, 0.1, goal, yaw, cfg)
            self.assertEqual(evaluate_success(sample, cfg), step == 5)
            previous = sample
        self.assertAlmostEqual(sample["linear_mps"], 0.0007)
        self.assertEqual(sample["physx_linear_mps"], 0.013)

    def test_motion_or_yaw_error_interrupts_the_office_hold(self):
        from rgbd_stage.office_arrival import measure_arrival

        cfg = SuccessConfig()
        goal = (0.0, 0.0)
        previous = {"xy": goal, "hold_s": 0.4}
        for xy, yaw_deg, angular, expected_error in (
            ((0.002, 0.0), 179.5, 0.0, 1.0),
            (goal, 175.0, 0.0, 5.5),
            (goal, 179.5, 0.025, 1.0),
        ):
            with self.subTest(xy=xy, yaw_deg=yaw_deg, angular=angular):
                sample = {
                    "xy": xy, "yaw_rad": math.radians(yaw_deg),
                    "linear_mps": 0.0, "angular_rad_s": angular,
                }
                measure_arrival(sample, previous, 0.1, goal, math.radians(-179.5), cfg)
                self.assertAlmostEqual(sample["yaw_error_deg"], expected_error)
                self.assertEqual(sample["hold_s"], 0.0)
                self.assertFalse(evaluate_success(sample, cfg))

    def test_risk_weight_changes_only_penalty_for_closing_on_the_box(self):
        values = dict(previous_clearance=0.15, clearance=0.10)
        base = approach_penalty(**values)
        stronger = approach_penalty(**values, weights=RewardWeights(risk=0.60))
        self.assertAlmostEqual(base, -0.20 * (0.30 - 0.10) / 0.30)
        self.assertAlmostEqual(stronger, 3 * base)
        self.assertEqual(approach_penalty(0.10, 0.15), 0.0)
        self.assertEqual(approach_penalty(math.inf, math.inf), 0.0)

    def test_only_collision_or_precise_arrival_gets_terminal_reward(self):
        args = dict(
            previous_action=(8.0, 8.0), action=(8.0, 8.0),
            prev_distance=1.0, distance=0.98, near_goal=False, heading_error_rad=0.0,
        )
        self.assertAlmostEqual(step_reward(**args, collision=False, success=False), 0.08)
        self.assertAlmostEqual(step_reward(**args, collision=False, success=True), 20.08)
        self.assertAlmostEqual(step_reward(**args, collision=True, success=True), -9.92)

    def test_office_validation_and_test_have_new_start_and_goal_pairs(self):
        sets = {}
        for split in ("train", "validation", "test"):
            tasks = load_tasks(
                ROOT / "office_nav/configs/fusion" / f"office_finetune_{split}.json",
                expected_split=split,
            )
            self.assertTrue(any(task.obstacle is not None for task in tasks))
            self.assertTrue(any(task.obstacle is None for task in tasks))
            self.assertEqual({task.cart_mode for task in tasks}, {"park_east"})
            sets[split] = {(task.start_xy, task.goal_xy) for task in tasks}
            self.assertEqual(len(sets[split]), len(tasks))

        self.assertFalse(sets["train"] & sets["validation"])
        self.assertFalse(sets["train"] & sets["test"])
        self.assertFalse(sets["validation"] & sets["test"])

    def test_resume_keeps_optimizer_steps_and_publishes_cumulative_checkpoint(self):
        import gymnasium as gym
        import torch
        from stable_baselines3 import PPO

        from rgbd_stage.run_office_finetune import fine_tune

        class TinyOffice(gym.Env):
            observation_space = gym.spaces.Box(-1, 1, (1,), dtype=np.float32)
            action_space = gym.spaces.Box(-1, 1, (2,), dtype=np.float32)
            weights = RewardWeights()
            tasks = (SimpleNamespace(id="test-train"),)

            def reset(self, *, seed=None, options=None):
                super().reset(seed=seed)
                return np.zeros(1, dtype=np.float32), {}

            def step(self, action):
                return np.zeros(1, dtype=np.float32), float(action[0]), True, False, {
                    "task_id": "test-train", "success": True, "collision": False,
                    "timed_out": False, "position_error_m": 0.0,
                }

        threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, threads)
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            parent = out / "parent.zip"
            policy = PPO("MlpPolicy", TinyOffice(), n_steps=64, batch_size=64, n_epochs=1, seed=1)
            policy.learn(64)
            policy.save(parent)
            initial = next(iter(policy.policy.optimizer.state.values()))["step"].item()
            result = fine_tune(
                policy, TinyOffice(),
                SimpleNamespace(
                    model=parent, out=out, rollout=64, steps=64, save_every=64,
                    seed=1, device="cpu", resume=True, learning_rate=0.0003,
                    stop_at=None, lab_timing=False, policy_sensors=False,
                ),
            )
            self.assertEqual(result["start_steps"], 64)
            self.assertEqual(result["total_steps"], 128)
            self.assertTrue((out / "office_finetune_000128.zip").is_file())
            latest = next(iter(policy.policy.optimizer.state.values()))["step"].item()
            self.assertEqual(latest, initial + 1)

    def test_deadline_keeps_only_complete_rollouts(self):
        from rgbd_stage.run_office_finetune import next_checkpoint_steps

        self.assertEqual(next_checkpoint_steps(512, 128, 85, 0.25), 256)
        self.assertEqual(next_checkpoint_steps(512, 128, 35, 0.25), 0)
        self.assertEqual(next_checkpoint_steps(512, 128, 200, 0.25), 512)
