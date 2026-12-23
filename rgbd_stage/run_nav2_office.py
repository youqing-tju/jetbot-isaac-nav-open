"""Run Office Nav2 baseline or Nav2 plus local PPO takeover."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import traceback


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    from office_nav.evaluation.office_abc import load_abc_tasks

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", required=True, type=Path)
    parser.add_argument("--mode", choices=("A", "B"), required=True)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--task-id", action="append")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--record", action="store_true")
    parser.add_argument("--policy-device", default="cuda")
    args = parser.parse_args()
    if args.mode == "B" and args.model is None:
        parser.error("B mode requires --model")
    if args.record and (args.task_id is None or len(args.task_id) != 1):
        parser.error("--record requires exactly one --task-id")

    suite = load_abc_tasks(args.suite)
    tasks = suite["tasks"]
    if args.task_id:
        ids = set(args.task_id)
        tasks = [task for task in tasks if task["id"] in ids]
        if len(tasks) != len(ids):
            parser.error("Every requested task must be present in the Office ABC suite")
    scene = Path(os.environ["JETBOT_RGBD_SCENE"])
    if hashlib.sha256(scene.read_bytes()).hexdigest() != suite["scene_sha256"]:
        raise ValueError("Office ABC suite does not match JETBOT_RGBD_SCENE")
    args.out.mkdir(parents=True, exist_ok=False)

    from isaacsim import SimulationApp

    experience = Path(os.environ["JETBOT_ISAAC"]) / "apps/isaacsim.exp.full.kit"
    app = SimulationApp({
        "headless": True,
        "fast_shutdown": True,
        "multi_gpu": False,
        "width": 640,
        "height": 480,
        "extra_args": ["--enable", "isaacsim.ros2.bridge"],
    }, experience=str(experience))
    runtime = None
    try:
        from rgbd_stage.nav2_office_runtime import Nav2OfficeRuntime, write_result

        model = None
        if args.mode == "B" and args.model is not None:
            from stable_baselines3 import PPO

            model = PPO.load(args.model, device=args.policy_device)
        runtime = Nav2OfficeRuntime(
            app, args.suite, out=args.out, record=args.record, model=model,
        )
        episodes = [runtime.run_episode(task, mode=args.mode) for task in tasks]
        recording = None
        if args.record:
            recording = {
                "file": "office-live.mp4",
                "fps": 10.0,
                "frames": episodes[0]["terminal"]["step"] + 1,
            }
        write_result(
            args.out / "result.json",
            suite_path=args.suite,
            scene_path=scene,
            mode=args.mode,
            episodes=episodes,
            checkpoint_path=args.model if args.mode == "B" else None,
            recording=recording,
        )
        print("OFFICE_ABC_EPISODES " + json.dumps([
            {"task_id": row["task_id"], "outcome": row["outcome"], "simulation_s": row["simulation_s"]}
            for row in episodes
        ]), flush=True)
    except Exception:
        details = traceback.format_exc()
        (args.out / "error.txt").write_text(details, encoding="utf-8")
        print(details, file=sys.stderr, flush=True)
        raise
    finally:
        if runtime is not None:
            runtime.close()
        app.close()


if __name__ == "__main__":
    main()
