"""Stable-Baselines3 callbacks for reproducible fusion training."""

import hashlib
import json
import shutil
import tempfile
from pathlib import Path

import torch
from stable_baselines3.common.callbacks import BaseCallback

from .joint_curriculum import PPO_PARAMETERS
from .release import sha256_file, write_json_atomic, write_model_manifest


def aligned_steps_per_env(target: int, num_envs: int) -> int:
    """Choose a rollout length at or below 1024 that exactly reaches target."""
    if target < 1 or num_envs < 1 or target % num_envs:
        raise ValueError("Training steps must be divisible by the environment count")
    total_per_env = target // num_envs
    upper = min(1024, max(16, total_per_env))
    return next(steps for steps in range(upper, 0, -1) if total_per_env % steps == 0)


def steps_per_env_for_rollout(target: int, num_envs: int, rollout_size: int) -> int:
    """Keep rollout and total budgets exact while changing vector width."""
    if (
        target < 1
        or num_envs < 1
        or rollout_size < num_envs
        or rollout_size % num_envs
        or target % rollout_size
    ):
        raise ValueError("Rollout size must divide the target and environment count")
    return rollout_size // num_envs


def learning_timesteps(target: int, current: int, resume: bool) -> int:
    """Account for SB3 adding the current count when reset_num_timesteps=False."""
    if target < 0 or current < 0 or current > target:
        raise ValueError("Invalid training timestep budget")
    return target - current if resume else target


def finetune_total_steps(parent_steps: int, additional_steps: int) -> int:
    """Return the absolute model step count after a positive fine-tuning budget."""
    if parent_steps < 0 or additional_steps < 1:
        raise ValueError("Fine-tuning requires a parent and a positive additional budget")
    return parent_steps + additional_steps


def flush_ppo_training_metrics(model, update_origin: int = 0) -> None:
    """Flush SB3 2.8's final train section, which is recorded after normal dump_logs."""
    model.logger.record("time/total_timesteps", int(model.num_timesteps))
    model.logger.record(
        "time/iterations", (int(model._n_updates) - int(update_origin)) // int(model.n_epochs)
    )
    model.logger.dump()


class FusionCheckpointCallback(BaseCallback):
    def __init__(self, run_dir, num_envs: int, interval: int = 50_000, origin: int = 0):
        if num_envs < 1 or interval < num_envs or origin < 0:
            raise ValueError("Checkpoint interval must cover at least one vector step")
        self.run_dir = Path(run_dir)
        self.checkpoint_dir = self.run_dir / "checkpoints"
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.interval = interval
        self.num_envs = num_envs
        self.origin = origin
        self.next_checkpoint = origin + interval
        self.save_freq = max(interval // num_envs, 1)
        self._last_saved_steps = -1
        super().__init__()

    def init_callback(self, model) -> None:
        super().init_callback(model)
        current = int(self.model.num_timesteps)
        relative = current - self.origin
        if relative > self.interval or (self.origin > 0 and relative >= self.interval):
            self.next_checkpoint = self.origin + (relative // self.interval + 1) * self.interval

    def _on_step(self) -> bool:
        if self.num_timesteps >= self.next_checkpoint:
            self._save_checkpoint()
            while self.next_checkpoint <= self.num_timesteps:
                self.next_checkpoint += self.interval
        return True

    def _on_training_end(self) -> None:
        self._save_checkpoint()

    def _save_checkpoint(self) -> None:
        actual_steps = int(self.model.num_timesteps)
        if actual_steps == self._last_saved_steps:
            return
        self.model.save(str(self.checkpoint_dir / f"checkpoint_{actual_steps}_steps.zip"))
        self.model.save(str(self.run_dir / "latest.zip"))
        self._last_saved_steps = actual_steps


def policy_digest(policy) -> str:
    digest = hashlib.sha256()
    for name, tensor in sorted(policy.state_dict().items()):
        value = tensor.detach().cpu().contiguous()
        header = json.dumps([name, str(value.dtype), list(value.shape)], separators=(",", ":")).encode()
        digest.update(len(header).to_bytes(8, "big"))
        digest.update(header)
        digest.update(value.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def validate_joint_ppo(model, checkpoint: dict) -> None:
    expected_steps = checkpoint["step"]
    actual = {
        "batch_size": model.batch_size,
        "n_epochs": model.n_epochs,
        "learning_rate": float(model.lr_schedule(0.5)),
        "gamma": model.gamma,
        "gae_lambda": model.gae_lambda,
        "clip_range": float(model.clip_range(0.5)),
        "ent_coef": model.ent_coef,
    }
    if (
        model.num_timesteps != expected_steps
        or model.n_envs != checkpoint["num_envs"]
        or model.n_envs * model.n_steps != checkpoint["rollout_size"]
        or model._n_updates != checkpoint["n_updates"]
        or model._n_updates != expected_steps // checkpoint["rollout_size"] * PPO_PARAMETERS["n_epochs"]
        or model.seed != checkpoint["seed"]
        or actual != PPO_PARAMETERS
        or getattr(model.policy.features_extractor, "mode", None) != "depth"
        or model.policy.net_arch != [128, 128]
        or not model.policy.optimizer.state
        or policy_digest(model.policy) != checkpoint["policy_sha256"]
    ):
        raise ValueError("Saved PPO does not match the joint checkpoint contract")


class JointCheckpointCallback(BaseCallback):
    """Save completed PPO updates at the curriculum's absolute checkpoint steps."""

    def __init__(self, run_dir, checkpoint_steps, binding):
        super().__init__()
        self.run_dir = Path(run_dir)
        self.steps = frozenset(checkpoint_steps)
        self.binding = dict(binding)
        self.start = None
        self.last_logged = None

    def _on_training_start(self):
        self.start = self.model.num_timesteps
        self.last_logged = self.start
        (self.run_dir / "checkpoints").mkdir(exist_ok=True)

    def _on_step(self) -> bool:
        return True

    def _on_rollout_start(self):
        self._after_optimization()

    def _on_training_end(self):
        self._after_optimization()

    def _after_optimization(self):
        step = int(self.model.num_timesteps)
        if step == self.last_logged:
            return
        rollout_size = self.binding["rollout_size"]
        epoch_count = self.binding["n_epochs"]
        updates = int(self.model._n_updates)
        if step % rollout_size or updates != step // rollout_size * epoch_count:
            raise RuntimeError(f"Checkpoint step {step} has {updates} updates outside the optimization grid")
        self.model.dump_logs(iteration=(step - self.start) // rollout_size)
        self.last_logged = step
        if step not in self.steps:
            return
        checkpoints = self.run_dir / "checkpoints"
        final = checkpoints / str(step)
        if final.exists():
            raise FileExistsError(final)
        with tempfile.TemporaryDirectory(prefix=".saving-", dir=checkpoints) as directory:
            staging = Path(directory)
            weight = staging / f"checkpoint_{step}_steps.zip"
            self.model.save(str(weight))
            metadata = {
                **self.binding,
                "schema_version": 1,
                "mode": "depth",
                "step": step,
                "n_updates": updates,
                "policy_sha256": policy_digest(self.model.policy),
                "weight_sha256": sha256_file(weight),
            }
            write_json_atomic(staging / "checkpoint.json", metadata)
            write_model_manifest(
                staging, weight, "depth", metadata["code_commit"],
                short_training=metadata["smoke"], joint_training=metadata,
            )
            staging.rename(final)
            latest = self.run_dir / ".latest.zip"
            shutil.copyfile(final / weight.name, latest)
            latest.replace(self.run_dir / "latest.zip")
