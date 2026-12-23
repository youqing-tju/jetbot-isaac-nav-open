import inspect
import json
import tempfile
import unittest
from pathlib import Path

import office_nav.fusion.training as training_utils
from office_nav.fusion.training import (
    FusionCheckpointCallback,
    aligned_steps_per_env,
    learning_timesteps,
    steps_per_env_for_rollout,
)


class _FakeModel:
    def __init__(self):
        self.num_timesteps = 50_000
        self.saved = []

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"checkpoint")
        self.saved.append(path)


class FusionTrainingTest(unittest.TestCase):
    def test_joint_checkpoint_saves_updated_optimizer_and_resumes_remaining_rollout(self):
        from stable_baselines3 import PPO
        from stable_baselines3.common.env_util import make_vec_env
        import torch

        callback_type = getattr(training_utils, "JointCheckpointCallback", None)
        self.assertTrue(callable(callback_type))
        old_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, old_threads)
        env = make_vec_env("CartPole-v1", n_envs=2)
        self.addCleanup(env.close)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            binding = {"code_commit": "test", "smoke": True, "rollout_size": 8, "n_epochs": 2}
            model = PPO("MlpPolicy", env, n_steps=4, batch_size=8, n_epochs=2, device="cpu")
            model.learn(16, callback=callback_type(root, (8, 16), binding), log_interval=None)
            for step, updates in ((8, 2), (16, 4)):
                checkpoint = root / "checkpoints" / str(step)
                meta = json.loads((checkpoint / "checkpoint.json").read_text())
                saved = PPO.load(checkpoint / f"checkpoint_{step}_steps.zip", device="cpu")
                self.assertEqual((saved.num_timesteps, saved._n_updates, meta["n_updates"]), (step, updates, updates))
                self.assertTrue(saved.policy.optimizer.state)
                self.assertEqual(meta["policy_sha256"], training_utils.policy_digest(saved.policy))
            self.assertNotEqual(
                training_utils.policy_digest(PPO.load(root / "checkpoints/8/checkpoint_8_steps.zip").policy),
                training_utils.policy_digest(saved.policy),
            )
            parent = PPO.load(root / "checkpoints/8/checkpoint_8_steps.zip", device="cpu")
            parent.set_env(env, force_reset=True)
            attempt = root / "new_attempt"
            attempt.mkdir()
            parent.learn(
                learning_timesteps(16, parent.num_timesteps, resume=True),
                reset_num_timesteps=False, log_interval=None,
                callback=callback_type(attempt, (8, 16), binding),
            )
            self.assertEqual((parent.num_timesteps, parent._n_updates), (16, 4))
            self.assertFalse((attempt / "checkpoints/8").exists())
            self.assertFalse((attempt / "best.zip").exists())

    def test_final_ppo_flush_keeps_step_and_iteration_identity(self):
        function = getattr(training_utils, "flush_ppo_training_metrics", None)
        self.assertTrue(callable(function))
        self.assertIn("update_origin", inspect.signature(function).parameters)

        class Logger:
            def __init__(self):
                self.values = {}
                self.dumps = 0

            def record(self, key, value):
                self.values[key] = value

            def dump(self):
                self.dumps += 1

        class Model:
            num_timesteps = 1_247_232
            _n_updates = 232
            n_epochs = 2
            logger = Logger()

        model = Model()
        function(model, update_origin=186)
        self.assertEqual(model.logger.values["time/total_timesteps"], 1_247_232)
        self.assertEqual(model.logger.values["time/iterations"], 23)
        self.assertEqual(model.logger.dumps, 1)

    def test_finetune_budget_is_relative_to_parent(self):
        function = getattr(training_utils, "finetune_total_steps", None)
        self.assertTrue(callable(function))
        self.assertEqual(function(999_936, 247_296), 1_247_232)
        with self.assertRaises(ValueError):
            function(999_936, 0)

    def test_finetune_checkpoint_schedule_uses_parent_origin(self):
        self.assertIn("origin", inspect.signature(FusionCheckpointCallback).parameters)
        with tempfile.TemporaryDirectory() as directory:
            model = _FakeModel()
            model.num_timesteps = 999_936
            callback = FusionCheckpointCallback(
                directory, num_envs=256, interval=53_760, origin=999_936
            )
            callback.init_callback(model)
            self.assertEqual(callback.next_checkpoint, 1_053_696)

    def test_resume_keeps_future_checkpoints_on_the_parent_schedule(self):
        for current, expected in ((1_053_696, 1_107_456), (1_107_456, 1_161_216)):
            with self.subTest(current=current), tempfile.TemporaryDirectory() as directory:
                model = _FakeModel()
                model.num_timesteps = current
                callback = FusionCheckpointCallback(
                    directory, num_envs=256, interval=53_760, origin=999_936
                )
                callback.init_callback(model)
                self.assertEqual(callback.next_checkpoint, expected)

    def test_fixed_rollout_is_exact_across_benchmarked_environment_counts(self):
        for num_envs in (64, 128, 256, 384, 512):
            with self.subTest(num_envs=num_envs):
                steps = steps_per_env_for_rollout(999_936, num_envs, 10_752)
                self.assertEqual(steps * num_envs, 10_752)
                self.assertEqual(999_936 // 10_752, 93)

    def test_rollout_alignment_hits_formal_and_smoke_budgets_exactly(self):
        self.assertEqual(aligned_steps_per_env(1_000_000, 16), 625)
        self.assertEqual(aligned_steps_per_env(1_000_000, 64), 625)
        self.assertEqual(aligned_steps_per_env(2_048, 2), 1_024)

    def test_resume_learning_budget_ends_at_the_same_total_steps(self):
        self.assertEqual(learning_timesteps(100_000, 0, resume=False), 100_000)
        self.assertEqual(learning_timesteps(100_000, 50_000, resume=True), 50_000)

    def test_checkpoint_interval_counts_environment_steps_and_saves_latest(self):
        with tempfile.TemporaryDirectory() as directory:
            model = _FakeModel()
            callback = FusionCheckpointCallback(
                directory, num_envs=16, interval=50_000
            )
            self.assertEqual(callback.save_freq, 3_125)
            callback.init_callback(model)
            callback.n_calls = callback.save_freq - 1
            self.assertTrue(callback.on_step())
            expected = Path(directory) / "checkpoints/checkpoint_50000_steps.zip"
            self.assertTrue(expected.is_file())
            self.assertTrue((Path(directory) / "latest.zip").is_file())
            self.assertEqual(model.saved, [expected, Path(directory) / "latest.zip"])

    def test_checkpoint_uses_actual_vector_steps_when_interval_is_not_divisible(self):
        with tempfile.TemporaryDirectory() as directory:
            model = _FakeModel()
            callback = FusionCheckpointCallback(
                directory, num_envs=64, interval=50_000
            )
            callback.init_callback(model)
            model.num_timesteps = 49_984
            callback.n_calls = 780
            self.assertTrue(callback.on_step())
            self.assertEqual(model.saved, [])
            model.num_timesteps = 50_048
            self.assertTrue(callback.on_step())
            expected = Path(directory) / "checkpoints/checkpoint_50048_steps.zip"
            self.assertTrue(expected.is_file())
            self.assertEqual(model.saved, [expected, Path(directory) / "latest.zip"])

    def test_callback_saves_the_non_threshold_final_candidate(self):
        with tempfile.TemporaryDirectory() as directory:
            model = _FakeModel()
            model.num_timesteps = 999_936
            callback = FusionCheckpointCallback(directory, num_envs=256)
            callback.init_callback(model)
            callback.on_training_end()
            self.assertTrue(
                (Path(directory) / "checkpoints/checkpoint_999936_steps.zip").is_file()
            )
            self.assertTrue((Path(directory) / "latest.zip").is_file())


if __name__ == "__main__":
    unittest.main()
