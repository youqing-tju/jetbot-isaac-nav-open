#!/usr/bin/env python3
"""Run an L+D checkpoint in the full RGB-D Office on a fixed static task."""

from __future__ import annotations

import asyncio
import json
import math
import os
import sys
import traceback
from pathlib import Path

import numpy as np
import omni.kit.app
import omni.timeline
import omni.usd
from pxr import Usd, UsdGeom

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from office_nav.fusion.contract import evaluate_success
from office_nav.fusion.evidence import ablate_depth_observation
from office_nav.fusion.policy_io import FusionPolicyInput, wheel_targets_from_action
from office_nav.fusion.release import sha256_file, write_json_atomic
from office_nav.fusion.tasks import CONFIG_DIR, load_tasks
from rgbd_stage.observation_io import RgbdObservationIO, zero_robot_dynamics
from rgbd_stage.office_arrival import measure_arrival
from rgbd_stage.scene_config import load_config

from rgbd_stage.office_runtime import (
    ACTION, SUCCESS, PhysicsFeedback, WheelDrive, box_clearance, prepare_stage,
)


async def run_control_loop(app, timeline, feedback, drive, reader, model, task, trace, *, mask_depth):
    inputs = FusionPolicyInput()
    camera = UsdGeom.Xformable(reader.stage.GetPrimAtPath(reader.camera_path))
    last = feedback.time_s
    start = last
    dt = 1 / ACTION.control_hz
    previous = None
    goal_yaw = math.radians(task.goal_yaw_deg)
    for step in range(task.max_steps + 1):
        await feedback.wait_until(app, start + step * dt)
        sample = drive.read()
        now = feedback.time_s
        if not timeline.is_playing() or sample["z"] < -0.25 or now - last > 1.5 * dt:
            raise RuntimeError(f"Invalid physics progression at step {step}: dt={now - last:.4f}")
        if not np.allclose(sample["wheel_target_rad_s"], drive.commanded, atol=1e-5, rtol=0):
            raise RuntimeError(
                f"Wheel target readback at step {step}: requested {drive.commanded}, "
                f"read {sample['wheel_target_rad_s']}"
            )
        camera_pose = camera.ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        sample["camera_xyz"] = list(camera_pose.ExtractTranslation())
        measure_arrival(sample, previous, now - last, task.goal_xy, goal_yaw, SUCCESS)
        previous, last = sample, now
        sample.update(step=step, sim_s=now - start, contacts=sorted(feedback.contacts))
        if task.obstacle:
            sample["box_clearance_m"] = box_clearance(sample["xy"], task.obstacle, reader.cfg["robot"]["radius_m"])
        outcome = None
        if feedback.contacts:
            outcome = "collision"
        elif evaluate_success(sample, SUCCESS):
            outcome = "success"
        elif step == task.max_steps:
            outcome = "timeout"

        targets = (0.0, 0.0)
        if outcome is None:
            raw = reader.read_sync()
            observation = inputs.observe(
                raw["depth"], raw["lidar"][:, :2], robot_xy=sample["xy"],
                robot_yaw_rad=sample["yaw_rad"], goal_xy=task.goal_xy, goal_yaw_rad=goal_yaw,
                measured_wheel_rad_s=sample["wheel_rad_s"], previous_wheel_rad_s=drive.commanded,
            )
            if step == 0:
                np.savez_compressed(Path(trace.name).with_name("first_observation.npz"), **observation)
            if mask_depth:
                observation = ablate_depth_observation(observation)
            action, _ = model.predict(observation, deterministic=True)
            targets = wheel_targets_from_action(action, ACTION)
            sample["policy_target_rad_s"] = targets
            sample["depth_valid_fraction"] = float(observation["depth_history"][0, -1, 1].mean())
            sample["lidar_front_min_m"] = float(observation["lidar_history"][0, -1, 155:206].min() * 12.0)
        drive.command(targets)
        sample["command_rad_s"] = targets
        trace.write(json.dumps(sample, allow_nan=False) + "\n")
        if outcome is not None:
            return outcome, sample


async def deploy(app, out_dir, model_path, task, mask_depth):
    import torch
    from stable_baselines3 import PPO

    torch.set_num_threads(1)
    model = PPO.load(str(model_path), device="cpu")
    cfg = load_config()
    cfg["robot"].update(start_xy=task.start_xy, yaw_deg=task.start_yaw_deg)
    result = {
        "scene": cfg["scene"], "model": str(model_path), "weight_sha256": sha256_file(model_path),
        "task_id": task.id, "start_xy": task.start_xy, "goal_xy": task.goal_xy,
        "goal_yaw_deg": task.goal_yaw_deg, "obstacle": task.obstacle, "depth_masked": mask_depth,
        "control_hz": ACTION.control_hz,
    }
    timeline = omni.timeline.get_timeline_interface()
    drive = None
    try:
        print(f"FUSION_DEPLOY_OPEN {cfg['scene']}", flush=True)
        ok, error = await omni.usd.get_context().open_stage_async(cfg["scene"])
        if not ok:
            raise RuntimeError(f"Could not open Office USD: {error}")
        stage = omni.usd.get_context().get_stage()
        result["disabled_legacy_wheel_graphs"] = prepare_stage(stage, cfg, task)
        result["camera_prim"] = cfg["camera"]["prim"]
        print(f"FUSION_DEPLOY_STAGE_READY disabled={result['disabled_legacy_wheel_graphs']}", flush=True)
        feedback = PhysicsFeedback(cfg["robot"]["prim"])
        reader = RgbdObservationIO(stage, cfg)
        await reader.init()
        print("FUSION_DEPLOY_SENSORS_ATTACHED", flush=True)
        timeline.play()
        await feedback.wait_until(app, 0.2)
        with Usd.EditContext(stage, stage.GetSessionLayer()):
            reset = zero_robot_dynamics(stage, cfg)
        if not reset["wheel_targets_zero"]:
            raise RuntimeError("Could not reset JetBot wheel targets")
        drive = WheelDrive(cfg["robot"]["prim"])
        feedback.contacts.clear()
        await feedback.wait_until(app, feedback.time_s + 0.8)
        print(f"FUSION_DEPLOY_READY {task.id} masked={mask_depth} {drive.read()}", flush=True)
        with (out_dir / "trace.jsonl").open("x", encoding="utf-8", buffering=1) as trace:
            outcome, terminal = await run_control_loop(
                app, timeline, feedback, drive, reader, model, task, trace, mask_depth=mask_depth,
            )
        result.update(outcome=outcome, terminal=terminal, ground_contact_seen=feedback.ground_contact_seen)
    except Exception as exc:
        result.update(outcome="error", error=str(exc))
        traceback.print_exc()
    finally:
        try:
            if drive is not None:
                drive.command((0.0, 0.0))
                result["final_wheel_targets_rad_s"] = drive.read()["wheel_target_rad_s"]
        finally:
            timeline.pause()
            write_json_atomic(out_dir / "result.json", result)
    print(f"FUSION_DEPLOY_RESULT {json.dumps(result, allow_nan=False)}", flush=True)
    return result["outcome"] != "error"


async def main():
    app = omni.kit.app.get_app()
    try:
        task_file = Path(os.environ.get("JETBOT_FUSION_TASK_FILE", CONFIG_DIR / "v1_validation.json"))
        task_id = os.environ.get("JETBOT_FUSION_TASK_ID", "V1-V01")
        task = next((task for task in load_tasks(task_file) if task.id == task_id), None)
        if task is None or task.cart_mode != "park_east":
            raise ValueError(f"Expected a fixed static task: {task_id}")
        model_path = Path(os.environ["JETBOT_FUSION_MODEL"]).resolve(strict=True)
        out_dir = Path(os.environ["JETBOT_FUSION_OUT"])
        out_dir.mkdir(parents=True, exist_ok=False)
        mask_depth = os.environ.get("JETBOT_FUSION_MASK_DEPTH", "0") == "1"
        ok = await deploy(app, out_dir, model_path, task, mask_depth)
    except Exception:
        traceback.print_exc()
        ok = False
    app.post_quit(0 if ok else 1)


asyncio.ensure_future(main())
