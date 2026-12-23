#!/usr/bin/env python3
"""Reset robot dynamics and cart phase, then verify a stationary state."""

from __future__ import annotations

import asyncio
import json
import os
import sys
import time
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
for path in (str(REPO_ROOT), str(SCRIPT_DIR)):
    if path not in sys.path:
        sys.path.insert(0, path)

import omni.kit.app
import omni.timeline
import omni.usd

from rgbd_stage.scene_config import load_config
from rgbd_stage.observation_io import robot_dynamics, zero_robot_dynamics
from rgb_stage.ros_clock import RosClock
from rgb_stage.scene_control import CartController


LOG_DIR = Path(__file__).resolve().parent / "logs"
SETTLE_S = float(os.environ.get("JETBOT_SETTLE_SECONDS", "1.0"))
PHASE = float(os.environ.get("RESET_PHASE", "0.0"))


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
    controller = CartController(cfg).reset(PHASE)
    controller.apply(stage)
    clock = RosClock()
    state = {"frames": 0, "started": time.time(), "report": None}

    def on_update(event):
        if not timeline.is_playing():
            return
        state["frames"] += 1
        if state["report"] is None or not state["report"]["wheel_targets_zero"]:
            state["report"] = zero_robot_dynamics(stage, cfg)
        if (
            time.time() - state["started"] < SETTLE_S
            or state["frames"] < 15
            or not state["report"]["wheel_targets_zero"]
        ):
            if state["frames"] > 600:
                print("RGBD_RESET_ERROR dynamics unavailable", flush=True)
                os._exit(2)
            return
        dynamics = robot_dynamics(cfg)
        record = {
            "phase": PHASE,
            "cart": {"state": controller.state, "x": controller.x, "active": controller.active},
            "settle_wall_seconds": SETTLE_S,
            "task_start_sim_time": clock.now(),
            "reset": state["report"],
            "dynamics": dynamics,
        }
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        (LOG_DIR / "reset_scene.json").write_text(
            json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        reset_dynamics = state["report"].get("dynamics_after_reset", {})
        passed = (
            state["report"]["wheel_targets_zero"]
            and reset_dynamics.get("root_velocity_zero", False)
        )
        print(f"RGBD_RESET_DONE passed={passed} {json.dumps(record)}", flush=True)
        os._exit(0 if passed else 3)

    globals()["_subscription"] = app.get_update_event_stream().create_subscription_to_pop(
        on_update, name="rgbd_reset_scene"
    )
    timeline.play()
    print("RGBD_RESET_ARMED", flush=True)


asyncio.ensure_future(boot())
