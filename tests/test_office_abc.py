import json
from pathlib import Path

import pytest

from office_nav.evaluation.office_abc import load_abc_tasks, summarize_abc
from tools.visualization.office_abc_video import build_command


ROOT = Path(__file__).resolve().parents[1]
TASKS = ROOT / "office_nav/configs/fusion/office_abc_tasks.json"


def _episode(task_id, outcome, *, simulation_s=10.0, nav2_success=False):
    return {
        "task_id": task_id,
        "outcome": outcome,
        "simulation_s": simulation_s,
        "terminal": {
            "collision": outcome == "collision",
            "timed_out": outcome == "timeout",
            "nav2_success": nav2_success,
            "path_length_m": simulation_s * 0.1,
        },
    }


def test_load_abc_tasks_has_six_unique_frozen_tasks():
    suite = load_abc_tasks(TASKS)

    assert suite["schema"] == "jetbot-office-abc-v1"
    assert suite["scene_sha256"] == "b7a419d568bfd4f7889fabc6f984b53fcf0803087b5bcdff382f4df9af3ce750"
    assert len(suite["tasks"]) == 6
    assert len({task["id"] for task in suite["tasks"]}) == 6
    assert {task["family"] for task in suite["tasks"]} == {
        "stop", "cart", "box", "combined", "route"
    }
    for task in suite["tasks"]:
        assert task["start_xy"] != task["goal_xy"]
        assert task["max_steps"] > 0


def test_load_abc_tasks_rejects_duplicate_ids(tmp_path):
    suite = json.loads(TASKS.read_text(encoding="utf-8"))
    suite["tasks"][1]["id"] = suite["tasks"][0]["id"]
    path = tmp_path / "duplicate.json"
    path.write_text(json.dumps(suite), encoding="utf-8")

    with pytest.raises(ValueError, match="duplicate task id"):
        load_abc_tasks(path)


def test_summarize_abc_keeps_nav2_success_separate_from_strict_success():
    results = {
        "A": {"episodes": [
            _episode("task-1", "timeout", nav2_success=True),
            _episode("task-2", "collision"),
        ]},
        "B": {"episodes": [
            _episode("task-1", "success", simulation_s=20.0),
            _episode("task-2", "timeout"),
        ]},
        "C": {"episodes": [
            _episode("task-1", "success", simulation_s=30.0),
            _episode("task-2", "success", simulation_s=40.0),
        ]},
        "C-final": {"episodes": [
            _episode("task-1", "timeout"),
            _episode("task-2", "collision"),
        ]},
    }

    summary = summarize_abc(results)

    assert summary["modes"]["A"]["strict_success"] == 0
    assert summary["modes"]["A"]["nav2_success"] == 1
    assert summary["modes"]["A"]["collision"] == 1
    assert summary["modes"]["A"]["timeout"] == 1
    assert summary["modes"]["B"]["strict_success"] == 1
    assert summary["modes"]["C"]["strict_success"] == 2
    assert summary["modes"]["C"]["mean_simulation_s"] == 35.0
    assert summary["tasks"]["task-1"]["A"]["outcome"] == "timeout"
    assert summary["tasks"]["task-1"]["A"]["nav2_success"] is True
    assert summary["tasks"]["task-1"]["C"]["strict_success"] is True


def test_abc_video_command_stacks_three_matched_videos():
    command = build_command("a.mp4", "b.mp4", "c.mp4", "abc.mp4")

    assert command[0] == "ffmpeg"
    assert any("hstack=2" in part and "vstack=2" in part for part in command)
    assert command[-1] == "abc.mp4"
