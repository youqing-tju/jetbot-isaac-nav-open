"""Exact rollout budgets and checkpoint lineage for joint avoidance."""

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from .release import sha256_file
from .tasks import CONFIG_DIR


STAGES = ("a", "b", "c")
ROLLOUT_SIZE = 10_752
CHECKPOINT_INTERVAL = 10 * ROLLOUT_SIZE
SEGMENT_BOUNDARIES = (0, *(ROLLOUT_SIZE * rollout for rollout in (93, 143, 193, 243, 293)))
MAX_STEPS = SEGMENT_BOUNDARIES[-1]
PPO_PARAMETERS = {
    "batch_size": 256,
    "n_epochs": 2,
    "learning_rate": 3e-4,
    "gamma": 0.99,
    "gae_lambda": 0.95,
    "clip_range": 0.2,
    "ent_coef": 0.005,
}


@dataclass(frozen=True)
class Segment:
    stage: str
    start_steps: int
    target_steps: int


@dataclass(frozen=True)
class CheckpointResult:
    stage: str
    step: int
    policy_sha256: str
    dynamic_ok: bool
    v1_ok: bool
    composite_ok: bool


def segment_for(stage: str, start_steps: int) -> Segment:
    if stage not in STAGES or start_steps not in SEGMENT_BOUNDARIES[:-1]:
        raise ValueError(f"Invalid joint segment start: {stage} at {start_steps}")
    index = SEGMENT_BOUNDARIES.index(start_steps)
    if index < STAGES.index(stage):
        raise ValueError(f"Joint stage {stage} is too early at {start_steps}")
    return Segment(stage, start_steps, SEGMENT_BOUNDARIES[index + 1])


def planned_checkpoints(segment: Segment) -> tuple[int, ...]:
    if segment != segment_for(segment.stage, segment.start_steps):
        raise ValueError(f"Unexpected joint segment budget: {segment}")
    return (
        *range(segment.start_steps + CHECKPOINT_INTERVAL, segment.target_steps, CHECKPOINT_INTERVAL),
        segment.target_steps,
    )


def decide_segment(
    segment: Segment, expected_steps: tuple[int, ...], results: tuple[CheckpointResult, ...]
) -> Literal["extend", "advance", "release", "budget_exhausted"]:
    history = planned_checkpoints(segment)
    first = SEGMENT_BOUNDARIES.index(segment.start_steps)
    while len(history) < len(expected_steps) and first > STAGES.index(segment.stage):
        first -= 1
        earlier = segment_for(segment.stage, SEGMENT_BOUNDARIES[first])
        history = (*planned_checkpoints(earlier), *history)
    if history != expected_steps or tuple(result.step for result in results) != history:
        raise ValueError("Joint stage decision requires all consecutive planned checkpoint results")
    if not all(result.stage == segment.stage for result in results):
        raise ValueError("Joint stage evidence contains a different stage")
    last = results[-3:]
    stable = (
        len({result.policy_sha256 for result in last}) == 3
        and all(result.dynamic_ok and result.v1_ok for result in last)
    )
    if stable and segment.stage == "c" and last[-1].composite_ok:
        return "release"
    if segment.target_steps == MAX_STEPS:
        return "budget_exhausted"
    if stable and segment.stage != "c":
        return "advance"
    return "extend"


def validate_joint_budget(stage, start, target, num_envs, rollout_size, interval, seed, *, smoke):
    if seed != 1:
        raise ValueError("Joint avoidance requires seed 1")
    if smoke:
        if (stage, num_envs, rollout_size, interval) != ("a", 2, 1024, 1024) or (
            (start, target) not in {(0, 1024), (1024, 2048)}
        ):
            raise ValueError("Joint smoke requires two environments and one 1024-step rollout per attempt")
        return Segment(stage, start, target), (target,)
    segment = segment_for(stage, start)
    if (target, num_envs, rollout_size, interval) != (
        segment.target_steps, 256, ROLLOUT_SIZE, CHECKPOINT_INTERVAL
    ):
        raise ValueError("Joint training requires the exact segment budget, 256 environments and 42 steps per environment")
    return segment, planned_checkpoints(segment)


def validate_segment_parent(segment: Segment, parent: dict | None, *, smoke=False) -> int:
    if parent is None:
        if segment.stage == "a" and segment.start_steps == 0:
            return 0
        raise ValueError("A continued joint segment requires a committed parent checkpoint")
    step = parent["step"]
    previous_stage = parent["stage"]
    if smoke:
        if (previous_stage, parent["segment_start"], parent["segment_target"], step, segment.start_steps) == (
            "a", 0, 1024, 1024, 1024
        ):
            return step
        raise ValueError("Invalid joint smoke parent")
    previous = segment_for(previous_stage, parent["segment_start"])
    if previous.target_steps != parent["segment_target"] or step not in planned_checkpoints(previous):
        raise ValueError("Joint parent checkpoint is outside its planned segment")
    same_segment = previous == segment and step < segment.target_steps
    previous_boundary = (
        step == previous.target_steps == segment.start_steps
        and STAGES.index(segment.stage) - STAGES.index(previous_stage) in (0, 1)
    )
    if not (same_segment or previous_boundary):
        raise ValueError("Joint parent checkpoint is outside the resume lineage")
    return step


def task_file_binding(path: Path, *, repo: Path = CONFIG_DIR.parents[2]) -> dict:
    return {
        "task_file": path.relative_to(repo).as_posix(),
        "task_file_sha256": sha256_file(path),
    }


def joint_run_root(path: Path, repo: Path) -> Path:
    runs = repo / "runs" / "fusion"
    root = path.resolve()
    if root.parent != runs or not root.name.startswith("joint_"):
        raise ValueError(f"Expected a joint run directory directly under {runs}: {path}")
    return root


def joint_attempt_root(output: Path, segment: Segment, repo: Path, *, smoke: bool) -> Path:
    path = output.resolve()
    if smoke:
        expected = "initial" if segment.start_steps == 0 else "resume"
        if path.name != expected or not path.parent.name.startswith("joint_depth_smoke"):
            raise ValueError(f"Unexpected joint smoke output directory: {path}")
        return joint_run_root(path.parent, repo)
    expected = f"segment_{segment.start_steps}_{segment.target_steps}"
    if (
        path.parent.name != expected
        or path.parent.parent.name != f"stage_{segment.stage}"
        or not path.name.startswith("attempt_")
        or not path.name.removeprefix("attempt_").isdigit()
    ):
        raise ValueError(f"Unexpected joint training attempt directory: {path}")
    return joint_run_root(path.parent.parent.parent, repo)
