#!/usr/bin/env python3
"""Open the RGB-D scene, reset dynamics, and attach the paired reader."""

from __future__ import annotations

import asyncio
import json
import os
import sys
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
from rgbd_stage.observation_io import RgbdObservationIO, zero_robot_dynamics
from rgb_stage.scene_control import CartController, create_camera_graph, sim_time


LOG_DIR = Path(__file__).resolve().parent / "logs"


async def boot():
    cfg = load_config()
    app = omni.kit.app.get_app()
    for _ in range(20):
        await app.next_update_async()
    ok, error = await omni.usd.get_context().open_stage_async(cfg["scene"])
    if not ok:
        raise RuntimeError(f"Scene open failed: {error}")
    for _ in range(60):
        await app.next_update_async()
    stage = omni.usd.get_context().get_stage()
    controller = CartController(cfg)
    controller.apply(stage)
    reset_report = zero_robot_dynamics(stage, cfg)
    create_camera_graph()
    reader = RgbdObservationIO(stage, cfg)
    await reader.init()
    timeline = omni.timeline.get_timeline_interface()
    timeline.play()

    def on_update(event):
        if not timeline.is_playing():
            return
        controller.step(float(event.payload.get("dt", 1.0 / 60.0)))
        controller.apply(stage)

    globals()["_cart_subscription"] = (
        app.get_update_event_stream().create_subscription_to_pop(
            on_update, name="rgbd_scene_cart"
        )
    )
    globals()["_reader"] = reader
    missing = [
        path
        for path in (
            cfg["camera"]["prim"],
            cfg["lidar"]["prim"],
            cfg["cart"]["prim"],
            cfg["robot"]["prim"],
        )
        if not stage.GetPrimAtPath(path).IsValid()
    ]
    report = {
        "scene": cfg["scene"],
        "version": cfg["version"],
        "loaded": True,
        "missing_prims": missing,
        "camera_graph": True,
        "depth_annotator": cfg["depth"]["annotator"],
        "shared_render_product": True,
        "reset": reset_report,
        "sim_time_at_ready": sim_time(),
    }
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    (LOG_DIR / "scene_rgbd_load.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"RGBD_SCENE_READY {json.dumps(report, ensure_ascii=False)}", flush=True)


asyncio.ensure_future(boot())
