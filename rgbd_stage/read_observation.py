#!/usr/bin/env python3
"""Capture three reset-separated, same-render-product RGB-D observations."""

from __future__ import annotations

import asyncio
import json
import os
import resource
import sys
import time
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
for path in (str(REPO_ROOT), str(SCRIPT_DIR)):
    if path not in sys.path:
        sys.path.insert(0, path)

import numpy as np
import omni.kit.app
import omni.timeline
import omni.usd

from rgbd_stage.scene_config import REPO, load_config
from rgbd_stage.observation_io import (
    RgbdObservationIO,
    robot_dynamics,
    zero_robot_dynamics,
)
from rgb_stage.ros_clock import RosClock
from rgb_stage.scene_control import CartController


OUT_DIR = Path(
    os.environ.get("JETBOT_SAMPLE_DIR", Path(__file__).resolve().parent / "samples")
)
PHASES = [
    float(value)
    for value in os.environ.get("JETBOT_PHASES", "0.0,0.35,0.5").split(",")
    if value.strip()
]
SETTLE_S = float(os.environ.get("JETBOT_SETTLE_SECONDS", "1.0"))


def save_rgb(path, rgb):
    from PIL import Image

    Image.fromarray(rgb[:, :, :3]).save(path)


async def boot():
    cfg = load_config()
    app = omni.kit.app.get_app()
    timeline = omni.timeline.get_timeline_interface()
    for _ in range(20):
        await app.next_update_async()
    ok, error = await omni.usd.get_context().open_stage_async(cfg["scene"])
    if not ok:
        raise RuntimeError(f"Scene open failed: {error}")
    for _ in range(60):
        await app.next_update_async()
    stage = omni.usd.get_context().get_stage()
    controller = CartController(cfg)
    clock = RosClock()
    reader = RgbdObservationIO(stage, cfg)
    await reader.init()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    records = []
    state = {}

    def fail(message):
        print(f"RGBD_READ_ERROR {message}", flush=True)
        os._exit(2)

    def start_sample(index):
        phase = PHASES[index]
        controller.reset(phase)
        controller.apply(stage)
        reset_report = zero_robot_dynamics(stage, cfg)
        state.clear()
        state.update(
            i=index,
            phase=phase,
            cart_x=controller.x,
            settle_until=time.time() + SETTLE_S,
            frames=0,
            lidar_wait=0,
            started=False,
            reset_report=reset_report,
            previous_frame=records[-1]["frame_index"] if records else 0,
        )

    def finish():
        observations_path = OUT_DIR / "observations.json"
        reset_path = OUT_DIR / "reset_check.json"
        observations_path.write_text(
            json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        passed = all(all(record["checks"].values()) for record in records)
        durations = [record["read_duration_ms"] for record in records]
        summary = {
            "schema_version": 1,
            "settle_wall_seconds": SETTLE_S,
            "phases": PHASES,
            "samples": records,
            "passed": passed,
            "mean_sync_read_ms": float(np.mean(durations)) if durations else None,
            "peak_process_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        }
        reset_path.write_text(
            json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print(
            f"RGBD_READ_DONE samples={len(records)} passed={passed} "
            f"mean_sync_read_ms={summary['mean_sync_read_ms']:.3f}",
            flush=True,
        )
        os._exit(0 if passed else 3)

    def on_update(event):
        if not timeline.is_playing():
            return
        state["frames"] += 1
        if not state["started"]:
            if not state["reset_report"]["wheel_targets_zero"]:
                state["reset_report"] = zero_robot_dynamics(stage, cfg)
            if state["frames"] > 600:
                fail("Robot dynamics did not reset within 600 update frames")
            if (
                time.time() < state["settle_until"]
                or state["frames"] < 15
                or not state["reset_report"]["wheel_targets_zero"]
            ):
                return
            state["started"] = True
            now = clock.now()
            state["task_start"] = now if now is not None else -1.0
            return

        obs = reader.read_sync()
        if len(obs["lidar"]) == 0 and state["lidar_wait"] < 60:
            state["lidar_wait"] += 1
            return
        dynamics = robot_dynamics(cfg)

        index = state["i"]
        sample_dir = OUT_DIR / f"reset_{index + 1:02d}"
        sample_dir.mkdir(parents=True, exist_ok=True)
        save_rgb(sample_dir / "rgb.png", obs["rgb"])
        np.save(sample_dir / "depth.npy", obs["depth"], allow_pickle=False)
        intensity = obs["lidar_intensity"]
        np.savez_compressed(
            sample_dir / "lidar.npz",
            points=obs["lidar"],
            intensity=intensity if intensity is not None else np.zeros((0,), np.float32),
        )
        depth = obs["depth"]
        finite = depth[np.isfinite(depth)]
        positive = finite[finite > 0]
        now_clock = clock.now()
        relative_dir = sample_dir.resolve().relative_to(REPO)
        checks = {
            "rgb_nonempty": bool(obs["rgb"].size > 0),
            "depth_nonempty": bool(depth.size > 0),
            "rgbd_aligned_shape": bool(obs["rgb"].shape[:2] == depth.shape[:2]),
            "depth_has_positive_range": bool(positive.size > 0),
            "depth_has_no_negative_range": bool(not np.any(finite < 0)),
            "lidar_nonempty": bool(len(obs["lidar"]) > 0),
            "fresh_frame": bool(obs["frame_index"] > state["previous_frame"]),
            "wheel_targets_zero": bool(state["reset_report"]["wheel_targets_zero"]),
            "root_velocity_zero": bool(
                state["reset_report"].get("dynamics_after_reset", {})["root_velocity_zero"]
            ),
            "physical_pose_matches_config": bool(
                dynamics.get("root_pose_xyz") is not None
                and abs(dynamics["root_pose_xyz"][0] - cfg["robot"]["start_xy"][0]) < 0.05
                and abs(dynamics["root_pose_xyz"][1] - cfg["robot"]["start_xy"][1]) < 0.05
            ),
            "pose_matches_config": bool(
                abs(obs["robot"]["x"] - cfg["robot"]["start_xy"][0]) < 0.05
                and abs(obs["robot"]["y"] - cfg["robot"]["start_xy"][1]) < 0.05
            ),
        }
        record = {
            "sample_index": index + 1,
            "frame_index": obs["frame_index"],
            "cart_phase": state["phase"],
            "cart_x_at_reset": round(float(state["cart_x"]), 3),
            "settle_wall_seconds": SETTLE_S,
            "task_start_sim_time": state["task_start"],
            "observation_sim_time": now_clock if now_clock is not None else obs["sim_time"],
            "timeline_sim_time": obs["sim_time"],
            "wall_time": obs["wall_time"],
            "read_duration_ms": obs["read_duration_ms"],
            "robot": obs["robot"],
            "dynamics": dynamics,
            "reset": state["reset_report"],
            "rgb": {
                "file": str(relative_dir / "rgb.png"),
                "width": obs["camera"]["width"],
                "height": obs["camera"]["height"],
                "encoding": "RGB8",
                "frame_id": obs["camera"]["frame_id"],
                "frame_index": obs["frame_index"],
            },
            "depth": {
                "file": str(relative_dir / "depth.npy"),
                "shape": list(depth.shape),
                "dtype": str(depth.dtype),
                "units": "m",
                "annotator": cfg["depth"]["annotator"],
                "frame_index": obs["frame_index"],
                "positive_min_m": float(positive.min()) if positive.size else None,
                "positive_max_m": float(positive.max()) if positive.size else None,
                "nonfinite_pixels": int((~np.isfinite(depth)).sum()),
            },
            "lidar": {
                "file": str(relative_dir / "lidar.npz"),
                "n_points": int(len(obs["lidar"])),
                "frame_id": cfg["lidar"]["frame_id"],
                "units": "m",
                "frame_index": obs["frame_index"],
            },
            "camera_intrinsics": {
                key: obs["camera"][key] for key in ("fx", "fy", "cx", "cy")
            },
            "checks": checks,
        }
        (sample_dir / "state.json").write_text(
            json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        records.append(record)
        print(
            f"RGBD_READ_OK {index + 1}/{len(PHASES)} frame={obs['frame_index']} "
            f"rgb={obs['rgb'].shape} depth={depth.shape} lidar={obs['lidar'].shape} "
            f"reset_root_zero={state['reset_report']['dynamics_after_reset']['root_velocity_zero']} "
            f"observed_root_zero={dynamics['root_velocity_zero']}",
            flush=True,
        )
        if index + 1 >= len(PHASES):
            finish()
        else:
            start_sample(index + 1)

    start_sample(0)
    timeline.play()
    globals()["_subscription"] = app.get_update_event_stream().create_subscription_to_pop(
        on_update, name="rgbd_read_observation"
    )
    globals()["_reader"] = reader
    print("RGBD_READER_ARMED", flush=True)


asyncio.ensure_future(boot())
