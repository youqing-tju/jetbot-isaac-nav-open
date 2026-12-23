"""Serializable behavior evidence and deterministic V1 candidate ranking."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback


REWARD_COMPONENTS = (
    "progress",
    "time",
    "smoothness",
    "heading",
    "collision",
    "success",
)
JOINT_REWARD_COMPONENTS = (*REWARD_COMPONENTS, "risk", "pass")
COLLISION_FLAGS = tuple(f"collision_{name}" for name in ("contact", "cart", "obstacle", "wall"))
PASS_NAMES = ("cart", "obstacle")
TRACE_FIELDS = (
    "task_id",
    "step",
    "x_m",
    "y_m",
    "yaw_rad",
    "position_error_m",
    "heading_error_rad",
    "action_left",
    "action_right",
    "target_left_wheel_rad_s",
    "target_right_wheel_rad_s",
    "actual_left_wheel_rad_s",
    "actual_right_wheel_rad_s",
    "clearance_m",
    "terminated",
    "truncated",
    "success",
    "collision",
    "stopped",
)
TRACE_NUMERIC_FIELDS = tuple(
    field
    for field in TRACE_FIELDS
    if field
    not in {
        "task_id",
        "terminated",
        "truncated",
        "success",
        "collision",
        "stopped",
    }
)


def classify_outcome(success, collision, timeout, stopped) -> str:
    if collision:
        return "collision"
    if success:
        return "success"
    if timeout:
        return "safe_stop" if stopped else "timeout"
    return "incomplete"


def summarize_evaluation_episodes(episodes: list[dict]) -> dict:
    count = len(episodes)
    successes = [episode for episode in episodes if episode["success"]]
    collisions = sum(episode["collision"] for episode in episodes)
    timeouts = sum(episode["timeout"] for episode in episodes)
    return {
        "success_count": len(successes),
        "collision_count": collisions,
        "timeout_count": timeouts,
        "safe_stop_count": sum(episode["outcome"] == "safe_stop" for episode in episodes),
        "success_rate": len(successes) / count,
        "collision_rate": collisions / count,
        "timeout_rate": timeouts / count,
        "mean_position_error_m": sum(ep["position_error_m"] for ep in episodes) / count,
        "mean_abs_heading_error_deg": sum(abs(ep["heading_error_deg"]) for ep in episodes) / count,
        "mean_success_completion_time_s": (
            sum(ep["completion_time_s"] for ep in successes) / len(successes) if successes else None
        ),
        "min_clearance_m": min(ep["min_clearance_m"] for ep in episodes),
    }


def ablate_depth_observation(observation: dict) -> dict:
    """Copy a policy observation and invalidate every temporal depth channel."""
    masked = {key: np.array(value, copy=True) for key, value in observation.items()}
    depth = masked["depth_history"]
    if depth.ndim < 3 or depth.shape[-3] != 2:
        raise ValueError("Expected depth history with distance and validity channels")
    depth[..., 0, :, :] = 1.0
    depth[..., 1, :, :] = 0.0
    return masked


def _validate_joint_obstacle_flags(row, steps):
    required = {*COLLISION_FLAGS, *(f"{name}_{suffix}" for name in PASS_NAMES for suffix in ("passed", "pass_step"))}
    if missing := required - row.keys():
        raise ValueError(f"Incomplete joint obstacle evidence: {sorted(missing)}")
    if not all(isinstance(row[key], (bool, np.bool_)) for key in (*COLLISION_FLAGS, "collision")):
        raise ValueError("Collision source flags must be boolean")
    if row["collision"] != any(row[key] for key in COLLISION_FLAGS):
        raise ValueError("Joint collision flag differs from the source flags")
    for name in PASS_NAMES:
        passed = row[f"{name}_passed"]
        event_step = row[f"{name}_pass_step"]
        if not isinstance(passed, (bool, np.bool_)) or passed != (event_step is not None):
            raise ValueError(f"Invalid joint pass latch: {name}")
        if passed and (type(event_step) is not int or not 1 <= event_step <= steps):
            raise ValueError(f"Invalid joint pass event step: {name}")
        if row["collision"] and event_step == steps:
            raise ValueError(f"Cannot earn a pass on the collision step: {name}")


def validate_trace_row(row: dict, *, joint: bool = False) -> dict:
    missing = set(TRACE_FIELDS) - row.keys()
    if missing:
        raise ValueError(f"Incomplete trace row: {sorted(missing)}")
    if not str(row["task_id"]):
        raise ValueError("Trace row requires a task ID")
    if int(row["step"]) < 1:
        raise ValueError("Trace steps are one-based")
    if not all(math.isfinite(float(row[field])) for field in TRACE_NUMERIC_FIELDS):
        raise ValueError("Trace row contains NaN or infinite metrics")
    for field in ("terminated", "truncated", "success", "collision", "stopped"):
        if not isinstance(row[field], (bool, np.bool_)):
            raise ValueError(f"Trace field must be boolean: {field}")
    if joint:
        steps = row["step"]
        if type(steps) is not int:
            raise ValueError("Joint trace step must be an integer")
        _validate_joint_obstacle_flags(row, steps)
        if not {"step_risk", "step_pass", "nearest_pending_obstacle"} <= row.keys():
            raise ValueError("Incomplete joint trace reward evidence")
        if not -0.200001 <= row["step_risk"] <= 0.0:
            raise ValueError("Joint step risk is outside its range")
        earned = sum(row[f"{name}_pass_step"] == steps for name in PASS_NAMES)
        if row["step_pass"] != 5.0 * earned or row["nearest_pending_obstacle"] not in (*PASS_NAMES, None):
            raise ValueError("Joint trace passage or nearest-obstacle evidence is invalid")
        if row["terminated"] != (row["success"] or row["collision"]) or sum(
            row[key] for key in ("success", "collision", "truncated")
        ) > 1:
            raise ValueError("Joint trace terminal flags disagree")
    return row


def validate_episode_row(row: dict, *, joint: bool = False) -> dict:
    components = JOINT_REWARD_COMPONENTS if joint else REWARD_COMPONENTS
    required = {
        "model_steps",
        "task_id",
        "family",
        "cart_phase_seconds",
        "obstacle_center_xyz",
        "obstacle_size_xyz",
        "steps",
        "min_clearance_m",
        "actual_linear_mps",
        "actual_angular_rad_s",
        "success",
        "collision",
        "timeout",
        "stopped",
        "outcome",
        "episode_return",
        *(f"reward_{name}" for name in components),
    }
    missing = required - row.keys()
    if missing:
        raise ValueError(f"Incomplete episode evidence: {sorted(missing)}")
    numeric = {
        "model_steps",
        "cart_phase_seconds",
        "steps",
        "min_clearance_m",
        "actual_linear_mps",
        "actual_angular_rad_s",
        "episode_return",
        *(f"reward_{name}" for name in components),
    }
    if not all(math.isfinite(float(row[field])) for field in numeric):
        raise ValueError("Episode evidence contains NaN or infinite metrics")
    if int(row["steps"]) < 1 or int(row["model_steps"]) < 0:
        raise ValueError("Episode evidence has invalid step counts")
    for field in ("obstacle_center_xyz", "obstacle_size_xyz"):
        value = row[field]
        if value is not None and (
            len(value) != 3 or not all(math.isfinite(float(item)) for item in value)
        ):
            raise ValueError(f"Invalid obstacle evidence: {field}")
    expected = classify_outcome(
        row["success"], row["collision"], row["timeout"], row["stopped"]
    )
    if row["outcome"] != expected:
        raise ValueError("Episode outcome does not match terminal flags")
    if joint:
        if (
            type(row["steps"]) is not int or type(row["model_steps"]) is not int
            or not all(isinstance(row[key], (bool, np.bool_)) for key in ("success", "collision", "timeout", "stopped"))
            or sum(row[key] for key in ("success", "collision", "timeout")) != 1
        ):
            raise ValueError("Joint episode must have exactly one boolean terminal reason")
        _validate_joint_obstacle_flags(row, row["steps"])
        if (
            row["reward_pass"] != 5.0 * sum(row[f"{name}_passed"] for name in PASS_NAMES)
            or row["reward_collision"] != (-10.0 if row["collision"] else 0.0)
            or row["reward_success"] != (20.0 if row["success"] else 0.0)
            or row["reward_risk"] > 0.0
        ):
            raise ValueError("Joint episode reward components disagree with recorded events")
        component_total = math.fsum(float(row[f"reward_{name}"]) for name in components)
        if not math.isclose(float(row["episode_return"]), component_total, abs_tol=1e-3, rel_tol=1e-5):
            raise ValueError("Joint episode return differs from the sum of reward components")
    return row


def validate_episode_jsonl(path: str | Path, *, joint: bool = False) -> int:
    path = Path(path)
    if not path.is_file():
        return 0
    count = 0
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                validate_episode_row(row, joint=joint)
            except (json.JSONDecodeError, ValueError) as exc:
                raise ValueError(f"Invalid episode JSONL at line {line_number}") from exc
            count += 1
    return count


def _array(value):
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "numpy"):
        value = value.numpy()
    return np.asarray(value)


def _scalar(info: dict, key: str):
    return _array(info[key]).reshape(-1)[0].item()


def _vector(info: dict, key: str) -> list[float]:
    return _array(info[key]).astype(np.float64).reshape(-1).tolist()


def joint_obstacle_evidence(info: dict, *, trace: bool = False) -> dict:
    row = {key: bool(_scalar(info, key)) for key in COLLISION_FLAGS}
    for name in PASS_NAMES:
        row[f"{name}_passed"] = bool(_scalar(info, f"{name}_passed"))
        row[f"{name}_pass_step"] = int(_scalar(info, f"{name}_pass_step")) or None
    if trace:
        nearest = int(_scalar(info, "nearest_pending_obstacle"))
        row.update(
            step_risk=float(_scalar(info, "step_risk")),
            step_pass=float(_scalar(info, "step_pass")),
            nearest_pending_obstacle=PASS_NAMES[nearest] if nearest >= 0 else None,
        )
    return row


class FusionEpisodeEvidenceCallback(BaseCallback):
    """Write one validated JSONL record for each completed vector episode."""

    def __init__(self, run_dir, tasks, *, joint_env=None, joint_stage=None):
        super().__init__()
        self.tasks = list(tasks)
        evidence_dir = Path(run_dir) / "evidence"
        evidence_dir.mkdir(parents=True, exist_ok=True)
        self.path = evidence_dir / "episodes.jsonl"
        self.rollouts_path = evidence_dir / "rollouts.jsonl"
        self._handle = None
        self.joint_env = joint_env
        self.joint_stage = joint_stage

    def _on_step(self) -> bool:
        for done, info in zip(
            self.locals.get("dones", []), self.locals.get("infos", []), strict=True
        ):
            if not done:
                continue
            task = self.tasks[int(_scalar(info, "task_index"))]
            success = bool(_scalar(info, "success"))
            collision = bool(_scalar(info, "collision"))
            timeout = bool(_scalar(info, "timeout"))
            stopped = bool(_scalar(info, "stopped"))
            obstacle_active = bool(_scalar(info, "obstacle_active"))
            row = {
                "model_steps": int(self.model.num_timesteps),
                "task_id": task.id,
                "family": task.family,
                "cart_phase_seconds": float(_scalar(info, "cart_phase_seconds")),
                "obstacle_center_xyz": (
                    _vector(info, "obstacle_center_xyz") if obstacle_active else None
                ),
                "obstacle_size_xyz": (
                    _vector(info, "obstacle_size_xyz") if obstacle_active else None
                ),
                "steps": int(_scalar(info, "steps")),
                "min_clearance_m": float(_scalar(info, "min_clearance_m")),
                "actual_linear_mps": float(_scalar(info, "actual_linear_mps")),
                "actual_angular_rad_s": float(_scalar(info, "actual_angular_rad_s")),
                "success": success,
                "collision": collision,
                "timeout": timeout,
                "stopped": stopped,
                "outcome": classify_outcome(success, collision, timeout, stopped),
            }
            joint = self.joint_env is not None
            components = JOINT_REWARD_COMPONENTS if joint else REWARD_COMPONENTS
            for name in components:
                row[f"reward_{name}"] = float(_scalar(info, f"reward_{name}"))
            if joint:
                row.update(joint_obstacle_evidence(info), episode_return=float(info["episode"]["r"]))
                if row["steps"] != info["episode"]["l"]:
                    raise ValueError("Joint terminal step counter differs from the VecEnv episode length")
            else:
                row["episode_return"] = sum(row[f"reward_{name}"] for name in components)
            validate_episode_row(row, joint=joint)
            if self._handle is None:
                self._handle = self.path.open("a", encoding="utf-8")
            self._handle.write(json.dumps(row, allow_nan=False) + "\n")
            self._handle.flush()
        return True

    def _on_rollout_end(self):
        if self.joint_env is None:
            return
        counts = self.joint_env.pop_joint_rollout_counts()
        if sum(counts["transitions"].values()) != self.model.n_steps * self.model.n_envs:
            raise ValueError("Joint transition counts do not match the completed rollout")
        row = {"stage": self.joint_stage, "model_steps": int(self.model.num_timesteps), **counts}
        with self.rollouts_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, allow_nan=False) + "\n")

    def _on_training_end(self) -> None:
        if self._handle is not None:
            self._handle.close()
            self._handle = None


def _group_summary(candidate: dict, name: str, default_count: int):
    group = candidate[name]
    summary = group.get("summary", group)
    count = int(group.get("task_count", summary.get("task_count", default_count)))
    return summary, count


def _count(summary: dict, count: int, name: str) -> int:
    if f"{name}_count" in summary:
        return int(summary[f"{name}_count"])
    if f"{name}_rate" not in summary:
        raise ValueError(f"Missing {name} count/rate")
    return int(round(float(summary[f"{name}_rate"]) * count))


def dynamic_retained(candidate: dict) -> bool:
    try:
        summary, count = _group_summary(candidate, "dynamic", 7)
        return (
            count == 7
            and _count(summary, count, "success") == 7
            and _count(summary, count, "collision") == 0
            and _count(summary, count, "timeout") == 0
        )
    except (KeyError, TypeError, ValueError):
        return False


def v1_candidate_sort_key(candidate: dict) -> tuple:
    v1, v1_count = _group_summary(candidate, "v1", 3)
    c1, c1_count = _group_summary(candidate, "composite", 3)
    v1_success = _count(v1, v1_count, "success")
    c1_success = _count(c1, c1_count, "success")
    collisions = _count(v1, v1_count, "collision") + _count(c1, c1_count, "collision")
    timeouts = _count(v1, v1_count, "timeout") + _count(c1, c1_count, "timeout")
    position = (
        float(v1["mean_position_error_m"]) * v1_count
        + float(c1["mean_position_error_m"]) * c1_count
    ) / (v1_count + c1_count)
    successful_time = []
    for summary, successes in ((v1, v1_success), (c1, c1_success)):
        value = summary.get("mean_success_completion_time_s")
        if successes and value is not None:
            successful_time.extend([float(value)] * successes)
    completion = sum(successful_time) / len(successful_time) if successful_time else math.inf
    clearance = min(float(v1["min_clearance_m"]), float(c1["min_clearance_m"]))
    steps = int(candidate.get("model_steps", candidate.get("step", 0)))
    return (
        -(v1_success + c1_success),
        collisions,
        timeouts,
        -v1_success,
        position,
        completion,
        -clearance,
        steps,
    )


def v1_stage_pass(candidate: dict) -> bool:
    """Require dynamic retention and exact success on every V1/C1 validation."""
    if not dynamic_retained(candidate):
        return False
    for name in ("v1", "composite"):
        summary, count = _group_summary(candidate, name, 3)
        if (
            count != 3
            or _count(summary, count, "success") != 3
            or _count(summary, count, "collision") != 0
            or _count(summary, count, "timeout") != 0
        ):
            return False
    return True


def select_v1_candidate(reports: list[dict]) -> dict:
    """Rank only candidates that preserve all seven dynamic validations."""
    eligible = [candidate for candidate in reports if dynamic_retained(candidate)]
    if not eligible:
        raise ValueError("No candidate satisfies dynamic retention")
    return sorted(eligible, key=v1_candidate_sort_key)[0]
