"""Check completeness and split safety of a fusion validation report."""

import argparse
import json
import math
from pathlib import Path

from office_nav.fusion.joint_curriculum import task_file_binding
from office_nav.fusion.release import (
    read_joint_checkpoint, sha256_file, validate_evaluation_file, validate_joint_evaluation_file,
)
from office_nav.fusion.tasks import load_tasks


def validate_evaluation_report(report):
    if report.get("status") != "PASS":
        raise ValueError("Evaluation execution did not complete")
    if report.get("test_split_accessed", True):
        raise ValueError("Evaluation accessed a frozen test split")
    validate_evaluation_file(report["task_file"])
    episodes = report.get("episodes", [])
    if len(episodes) != report.get("task_count") or not episodes:
        raise ValueError("Evaluation must contain exactly one record per task")
    if len({episode["task_id"] for episode in episodes}) != len(episodes):
        raise ValueError("Duplicate evaluation task records")
    required = {
        "success",
        "collision",
        "timeout",
        "steps",
        "position_error_m",
        "heading_error_deg",
        "min_clearance_m",
    }
    for episode in episodes:
        missing = required - episode.keys()
        if missing:
            raise ValueError(f"Incomplete evaluation episode: {sorted(missing)}")
        if not (episode["success"] or episode["collision"] or episode["timeout"]):
            raise ValueError("Evaluation episode has no terminal reason")
        if episode["steps"] < 1 or not all(
            math.isfinite(float(episode[name]))
            for name in ("position_error_m", "heading_error_deg", "min_clearance_m")
        ):
            raise ValueError("Evaluation episode contains invalid metrics")


def joint_report_identity(task_file: Path, checkpoint: dict) -> dict:
    binding = task_file_binding(task_file)
    role = task_file.stem.removesuffix("_validation")
    if checkpoint["seed"] != 1 or binding != checkpoint["validation_files"].get(role):
        raise ValueError("Validation file does not match the joint checkpoint")
    return {
        **binding,
        "validation_role": role,
        "mode": "depth",
        "seed": 1,
        "model_steps": checkpoint["step"],
        "stage": checkpoint["stage"],
        "code_commit": checkpoint["code_commit"],
        "weight_sha256": checkpoint["weight_sha256"],
        "policy_sha256": checkpoint["policy_sha256"],
    }


def _artifact(episode, key, filename, root):
    name = episode.get(key)
    if not isinstance(name, str):
        raise ValueError(f"Missing joint evaluation artifact: {key}")
    path = Path(name).resolve()
    if (
        not path.is_relative_to(root) or path.name != filename or not path.is_file()
        or sha256_file(path) != episode.get(f"{key}_sha256")
    ):
        raise ValueError(f"Invalid joint evaluation artifact: {name}")
    return path


def _validate_joint_artifacts(episode, root):
    import numpy as np

    from office_nav.fusion.contract import ActionContract, FusionConfig, SuccessConfig
    from office_nav.fusion.evidence import COLLISION_FLAGS, PASS_NAMES, validate_trace_row

    task_id = episode["task_id"]
    trace_file = _artifact(episode, "trace_file", f"{task_id}.jsonl", root)
    depth_file = _artifact(episode, "depth_file", f"{task_id}_depth.npz", root)
    with trace_file.open(encoding="utf-8") as handle:
        trace = [validate_trace_row(json.loads(line), joint=True) for line in handle]
    if len(trace) != episode["steps"] or any(
        row["step"] != index or row["task_id"] != task_id
        or (index < len(trace) and (row["terminated"] or row["truncated"]))
        for index, row in enumerate(trace, 1)
    ):
        raise ValueError(f"Invalid joint trace order: {trace_file}")
    last = trace[-1]
    if (
        any(last[key] != episode[key] for key in ("success", "collision", "stopped", *COLLISION_FLAGS))
        or last["truncated"] != episode["timeout"]
        or not math.isclose(last["position_error_m"], episode["position_error_m"], abs_tol=1e-7)
        or not math.isclose(math.degrees(last["heading_error_rad"]), episode["heading_error_deg"], abs_tol=1e-7)
        or not math.isclose(math.fsum(row["step_risk"] for row in trace), episode["reward_risk"], abs_tol=1e-3, rel_tol=1e-5)
        or sum(row["step_pass"] for row in trace) != episode["reward_pass"]
    ):
        raise ValueError(f"Joint trace and episode evidence disagree: {trace_file}")
    if episode["success"]:
        success = SuccessConfig()
        required = math.ceil(success.hold_s * ActionContract().control_hz - 1e-6)
        if (
            len(trace) < required or episode["actual_linear_mps"] > success.stop_linear_mps + 1e-7
            or abs(episode["actual_angular_rad_s"]) > success.stop_angular_rad_s + 1e-7
            or not all(
                row["stopped"] and row["position_error_m"] <= success.position_m + 1e-7
                and abs(math.degrees(row["heading_error_rad"])) <= success.yaw_deg + 1e-6
                for row in trace[-required:]
            )
        ):
            raise ValueError(f"Joint success lacks the exact stop hold: {task_id}")
    expected_events = {"start": 0, "terminal": episode["steps"]}
    for obstacle in PASS_NAMES:
        key = f"{obstacle}_pass_step"
        event_step = episode[key]
        if any(row[key] != (event_step if event_step and row["step"] >= event_step else None) for row in trace):
            raise ValueError(f"Joint pass latch changed mid-episode: {trace_file}")
        if event_step is not None:
            expected_events[f"{obstacle}_pass"] = event_step
    for event, predicate in (
        ("near_obstacle", lambda row: row["clearance_m"] < 0.20),
        ("large_turn", lambda row: abs(row["action_left"] - row["action_right"]) >= 0.20),
    ):
        first = next((row["step"] for row in trace if predicate(row)), None)
        if first is not None:
            expected_events[event] = first
    with np.load(depth_file, allow_pickle=False) as sample:
        steps, events, depth, valid = (sample[k] for k in ("steps", "events", "depth_m", "valid_mask"))
    config = FusionConfig()
    if (
        steps.shape != events.shape or steps.ndim != 1 or len(steps) != len(expected_events)
        or steps[0] != 0 or events[0] != "start" or events[-1] != "terminal"
        or dict(zip(events.tolist(), steps.tolist(), strict=True)) != expected_events
        or depth.shape != (len(steps), config.image_height, config.image_width)
        or valid.shape != depth.shape or valid.dtype != bool or depth.dtype != np.float32
        or not np.array_equal(valid, np.isfinite(depth) & (depth >= config.depth_min_m) & (depth <= config.depth_max_m))
        or any(not np.array_equal(depth[i], depth[-1], equal_nan=True)
               for i in np.flatnonzero(steps == episode["steps"]))
    ):
        raise ValueError(f"Invalid joint depth evidence: {depth_file}")


def read_joint_validation_report(path: Path, task_file: Path, checkpoint: dict) -> dict:
    from office_nav.fusion.evidence import summarize_evaluation_episodes, validate_episode_row

    root = Path(checkpoint["run_root"]).resolve()
    if not path.resolve().is_relative_to(root):
        raise ValueError(f"Joint validation report is outside the run: {path}")
    report = json.loads(path.read_text(encoding="utf-8"))
    validate_evaluation_report(report)
    task_file = validate_joint_evaluation_file(task_file)
    identity = joint_report_identity(task_file, checkpoint)
    if (
        report.get("schema_version") != 3 or report.get("depth_ablation") is not False
        or report.get("candidate_selection_eligible") is not True or report.get("test_split_accessed") is not False
        or any(report.get(key) != value for key, value in identity.items())
    ):
        raise ValueError(f"Joint evaluation report has incompatible identity: {path}")
    tasks = load_tasks(task_file, expected_split="validation")
    episodes = report["episodes"]
    count = {"dynamic": 7, "v1": 3, "composite": 3}[identity["validation_role"]]
    if (
        type(report["task_count"]) is not int or len(tasks) != count or len(episodes) != count
        or [ep["task_id"] for ep in episodes] != [task.id for task in tasks]
        or report.get("trace_files") != [episode.get("trace_file") for episode in episodes]
    ):
        raise ValueError(f"Joint validation task order or evidence list is incomplete: {path}")
    for task, episode in zip(tasks, episodes, strict=True):
        validate_episode_row(episode, joint=True)
        if (
            (episode["family"], episode["seed"], episode["phase"]) != (task.family, task.seed, task.phase)
            or episode["model_steps"] != checkpoint["step"] or episode["steps"] > task.max_steps
            or (episode["timeout"] and episode["steps"] != task.max_steps)
            or not math.isclose(episode["episode_time_s"], episode["steps"] / 10, abs_tol=1e-7)
            or episode["completion_time_s"] != (episode["episode_time_s"] if episode["success"] else None)
        ):
            raise ValueError(f"Joint evaluation episode disagrees with its assigned task: {task.id}")
        _validate_joint_artifacts(episode, root)
    summary = summarize_evaluation_episodes(episodes)
    if report.get("summary") != summary:
        raise ValueError(f"Joint evaluation summary disagrees with the episodes: {path}")
    return {**report, "summary": summary}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--joint-model", type=Path)
    parser.add_argument("--task-file", type=Path)
    args = parser.parse_args()
    if args.joint_model is not None:
        if args.task_file is None:
            parser.error("--joint-model requires --task-file")
        report = read_joint_validation_report(args.report, args.task_file, read_joint_checkpoint(args.joint_model))
    else:
        report = json.loads(args.report.read_text(encoding="utf-8"))
        validate_evaluation_report(report)
    summary = report["summary"]
    print(
        "FUSION_EVALUATION_PASS "
        f"tasks={report['task_count']} success_rate={summary['success_rate']:.4f} "
        f"collision_rate={summary['collision_rate']:.4f} "
        f"timeout_rate={summary['timeout_rate']:.4f}"
    )


if __name__ == "__main__":
    main()
