"""Shared task and result contracts for the Office A/B/C comparison."""

from __future__ import annotations

import json
from pathlib import Path


SCENE_SHA256 = "b7a419d568bfd4f7889fabc6f984b53fcf0803087b5bcdff382f4df9af3ce750"
REQUIRED_TASK_IDS = {
    "OFFICE-TEST-STOP-01",
    "OFFICE-TEST-CART-01",
    "OFFICE-TEST-BOX-01-RIGHT",
    "OFFICE-TEST-BOX-01-LEFT",
    "OFFICE-REVIEW-WEST-NORTH",
    "OFFICE-TEST-ROUTE-01",
}


def load_abc_tasks(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("schema") != "jetbot-office-abc-v1":
        raise ValueError("Unexpected Office ABC task schema")
    if data.get("scene_sha256") != SCENE_SHA256:
        raise ValueError("Office ABC task scene hash does not match the frozen RGB-D scene")
    tasks = data.get("tasks")
    if not isinstance(tasks, list) or len(tasks) != len(REQUIRED_TASK_IDS):
        raise ValueError("Office ABC comparison requires exactly six tasks")
    ids = [task.get("id") for task in tasks]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate task id in Office ABC suite")
    if set(ids) != REQUIRED_TASK_IDS:
        raise ValueError("Office ABC suite task ids do not match the frozen comparison")
    for task in tasks:
        for field in ("start_xy", "goal_xy", "reference_xy", "gates"):
            if field not in task:
                raise ValueError(f"Task {task['id']} is missing {field}")
        if task["start_xy"] == task["goal_xy"]:
            raise ValueError(f"Task {task['id']} has identical start and goal")
        if int(task.get("max_steps", 0)) <= 0:
            raise ValueError(f"Task {task['id']} has no positive step budget")
    return data


def _episode_row(episode):
    terminal = episode.get("terminal") or {}
    outcome = episode.get("outcome") or terminal.get("outcome") or "error"
    nav2_success = bool(
        terminal.get("nav2_success")
        or episode.get("nav2_success")
        or episode.get("nav2_status") == 4
    )
    return {
        "task_id": episode.get("task_id"),
        "outcome": outcome,
        "strict_success": outcome == "success",
        "nav2_success": nav2_success,
        "collision": outcome == "collision" or bool(terminal.get("collision")),
        "timeout": outcome == "timeout" or bool(terminal.get("timed_out")),
        "simulation_s": float(episode.get("simulation_s", terminal.get("simulation_s", 0.0))),
        "path_length_m": float(terminal.get("path_length_m", 0.0)),
        "position_error_m": terminal.get("position_error_m"),
        "yaw_error_deg": terminal.get("yaw_error_deg"),
        "hold_s": terminal.get("hold_s", 0.0),
        "gate_pass_s": terminal.get("gate_pass_s", {}),
        "box_side": terminal.get("box_side"),
    }


def summarize_abc(results):
    modes = {}
    tasks = {}
    for mode, result in results.items():
        rows = [_episode_row(episode) for episode in result.get("episodes", [])]
        modes[mode] = {
            "episodes": len(rows),
            "strict_success": sum(row["strict_success"] for row in rows),
            "nav2_success": sum(row["nav2_success"] for row in rows),
            "collision": sum(row["collision"] for row in rows),
            "timeout": sum(row["timeout"] for row in rows),
            "mean_simulation_s": (
                sum(row["simulation_s"] for row in rows) / len(rows) if rows else 0.0
            ),
            "mean_path_length_m": (
                sum(row["path_length_m"] for row in rows) / len(rows) if rows else 0.0
            ),
        }
        for row in rows:
            tasks.setdefault(row["task_id"], {})[mode] = row
    return {"modes": modes, "tasks": tasks}
