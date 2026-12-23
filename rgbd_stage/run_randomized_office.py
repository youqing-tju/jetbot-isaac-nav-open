"""Replay geometry-reviewed randomized tasks on the complete Office USD."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import traceback

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def spaces():
    import gymnasium as gym

    observation = gym.spaces.Dict({
        "state": gym.spaces.Box(-1, 1, (10,), dtype=np.float32),
        "depth_history": gym.spaces.Box(0, 1, (4, 2, 120, 160), dtype=np.float32),
        "lidar_history": gym.spaces.Box(0, 1, (4, 360), dtype=np.float32),
    })
    return observation, gym.spaces.Box(-1, 1, (2,), dtype=np.float32)


def run_tasks(args, env, tasks, model=None, recorder=None):
    rows = []
    for task in tasks:
        markers = None
        if args.route_markers:
            from rgbd_stage.route_markers import set_route_markers

            markers = set_route_markers(env.stage, task["start_xy"], task["goal_xy"])
        observation, _ = env.reset(options={"task_id": task["id"], "hide_box": args.hide_box})
        depth_valid = float(observation["depth_history"][:, 1].mean())
        if observation["state"].shape != (10,) or depth_valid <= 0:
            raise RuntimeError("Office sensor and goal contract did not initialize")
        start_xy = env.previous["xy"]
        if recorder is not None:
            recorder.frame(start_xy, 0., {})
        probes = []
        sensor_frames = []
        ticks = args.smoke_ticks if model is None else task["max_steps"]
        with (args.out / f"{task['id']}.jsonl").open("w", encoding="utf-8") as trace:
            for step in range(ticks):
                record_sensors = args.capture_observations and (
                    args.capture_through_s is None or step * env.dt <= args.capture_through_s
                )
                if record_sensors:
                    sensor_frames.append({
                        **observation, "xy": np.asarray(env.previous["xy"]),
                        "yaw_rad": np.asarray(env.previous["yaw_rad"]),
                    })
                action = np.zeros(2, dtype=np.float32)
                if model is not None:
                    action, _ = model.predict(observation, deterministic=True)
                observation, _, terminated, truncated, info = env.step(action)
                trace.write(json.dumps(info, allow_nan=False) + "\n")
                if recorder is not None:
                    recorder.frame(info["xy"], info["simulation_s"], info["gate_pass_s"], done=info["success"])
                if info["cart"] is not None:
                    probes.append(info["cart"]["xy"])
                if terminated or truncated:
                    break
        if sensor_frames:
            np.savez_compressed(args.out / (task["id"] + ".observations.npz"), **{
                name: np.stack([row[name] for row in sensor_frames]) for name in sensor_frames[0]
            })
        max_cart_travel = max((float(np.linalg.norm(np.subtract(xy, probes[0]))) for xy in probes), default=0)
        if model is None:
            if info["collision"] or (task["cart"] is not None and max_cart_travel < .15):
                raise RuntimeError("Office smoke found a contact or failed to move the cart")
            outcome = "smoke_pass"
        elif info["success"]:
            outcome = "success"
        elif info["collision"]:
            outcome = "collision"
        elif info["pose_success"]:
            outcome = "arrived_without_required_gates"
        else:
            outcome = "timeout"
        row = {
            "task_id": task["id"], "outcome": outcome, "start_xy": start_xy,
            "first_depth_valid_fraction": depth_valid, "max_cart_displacement_m": max_cart_travel,
            "simulation_s": info["simulation_s"], "terminal": info,
        }
        if markers is not None:
            row["route_markers"] = markers
        rows.append(row)
        print("RANDOMIZED_OFFICE_EPISODE " + json.dumps({
            key: value for key, value in row.items() if key != "terminal"
        }), flush=True)
    return rows


def main():
    from office_nav.fusion.office_scenarios import review_tasks

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", required=True, type=Path)
    parser.add_argument("--task-id", action="append")
    parser.add_argument("--model", type=Path)
    parser.add_argument("--policy-device", default="cuda")
    parser.add_argument("--goal-mode", choices=("guided", "final"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--smoke-ticks", type=int, default=22)
    parser.add_argument("--hide-box", action="store_true")
    parser.add_argument("--route-markers", action="store_true", help="Show the legacy start and goal markers at the current poses")
    parser.add_argument("--record", action="store_true", help="Record a single live replay at simulation speed")
    parser.add_argument("--capture-observations", action="store_true", help="Save exact pre-action inputs for diagnostics")
    parser.add_argument("--capture-through-s", type=float, help="Keep only observations up to this simulation time")
    args = parser.parse_args()
    if args.capture_through_s is not None and (
        not args.capture_observations or not math.isfinite(args.capture_through_s) or args.capture_through_s < 0
    ):
        parser.error("--capture-through-s requires --capture-observations and a finite nonnegative time")
    if args.smoke_ticks < 1:
        parser.error("Provide a positive smoke length")
    report = json.loads(args.suite.read_text(encoding="utf-8"))
    tasks = review_tasks(report) if report["status"] == "geometric_review_examples" else report["tasks"]
    if args.task_id:
        ids = set(args.task_id)
        tasks = [task for task in tasks if task["id"] in ids]
        if len(tasks) != len(ids):
            parser.error("Each requested task must be present in the Office suite")
    if args.record and (args.model is None or len(tasks) != 1):
        parser.error("--record requires a model and exactly one Office task")
    scene = Path(os.environ["JETBOT_RGBD_SCENE"])
    scene_hash = hashlib.sha256(scene.read_bytes()).hexdigest()
    if scene_hash != report["scene_sha256"]:
        raise ValueError("Office suite does not match the source USD")
    args.out.mkdir(parents=True, exist_ok=False)
    from isaacsim import SimulationApp

    experience = Path(os.environ["JETBOT_ISAAC"]) / "apps/isaacsim.exp.full.kit"
    app = SimulationApp({
        "headless": True, "fast_shutdown": True, "multi_gpu": False,
        "width": 640, "height": 480, "extra_args": ["--enable", "isaacsim.ros2.bridge"],
    }, experience=str(experience))
    env = None
    try:
        from rgbd_stage.randomized_office_env import RandomizedOfficeEnv

        model = None
        if args.model:
            from stable_baselines3 import PPO

            model = PPO.load(args.model, device=args.policy_device)
        continuous_final_bearing = getattr(model, "continuous_final_bearing", False)
        observation, action = spaces()
        env = RandomizedOfficeEnv(
            app, tasks, observation, action, goal_mode=args.goal_mode,
            continuous_final_bearing=continuous_final_bearing,
        )
        recorder = None
        if args.record:
            from rgbd_stage.record_office_run import OfficeRunRecorder

            recorder = OfficeRunRecorder(env.stage, args.out / "office-live.mp4", tasks[0]["start_xy"], 1 / env.dt)
        try:
            rows = run_tasks(args, env, tasks, model, recorder)
        finally:
            if recorder is not None:
                recorder.close()
        result = {
            "scene_sha256": scene_hash, "suite_sha256": hashlib.sha256(args.suite.read_bytes()).hexdigest(),
            "checkpoint_sha256": hashlib.sha256(args.model.read_bytes()).hexdigest() if args.model else None,
            "goal_mode": args.goal_mode, "continuous_final_bearing": continuous_final_bearing,
            "hide_box": args.hide_box, "episodes": rows,
            "capture_through_s": args.capture_through_s,
        }
        if recorder is not None:
            result["recording"] = {"file": recorder.path.name, "fps": recorder.hz, "frames": recorder.frames}
            if recorder.frames != rows[0]["terminal"]["step"] + 1:
                raise RuntimeError("Office video frame count does not match the physics trace")
        (args.out / "result.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    except Exception:
        details = traceback.format_exc()
        (args.out / "error.txt").write_text(details, encoding="utf-8")
        print(details, file=sys.stderr, flush=True)
        raise
    finally:
        if env is not None:
            env.close()
        app.close()


if __name__ == "__main__":
    main()
