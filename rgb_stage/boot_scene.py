#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Launch frozen RGB scene: reset robot/cart, create ROS camera publisher graph, start playback.

Called via Isaac --exec by start_scene.sh; success marker:
    CAMERA_GRAPH: /camera/rgb 640x480 frame=camera_optical_frame
    SCENE_READY
"""
from __future__ import annotations

import asyncio
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import omni.kit.app
import omni.timeline
import omni.usd

from scene_control import (CartController, create_camera_graph, load_config,
                           set_robot_pose, sim_time)

LOG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'logs')


async def boot():
    cfg = load_config()
    app = omni.kit.app.get_app()
    for _ in range(20):
        await app.next_update_async()
    ok, err = await omni.usd.get_context().open_stage_async(cfg['scene'])
    if not ok:
        print('SCENE_OPEN_FAILED', err, flush=True)
        return
    for _ in range(60):
        await app.next_update_async()
    stage = omni.usd.get_context().get_stage()

    pose = set_robot_pose(stage, cfg)
    ctrl = CartController(cfg)
    ctrl.apply(stage)
    print(f'CART_RESET phase={cfg["cart"].get("phase", 0.0)} state={ctrl.state} x={ctrl.x:.2f}',
          flush=True)

    camera_ok = True
    try:
        create_camera_graph()
    except Exception as exc:
        camera_ok = False
        print(f'CAMERA_GRAPH_FAILED: {exc}', flush=True)

    missing = [p for p in (cfg['camera']['prim'], cfg['lidar']['prim'],
                           '/World/moving_obstacle_1', '/World/jetbot') 
               if not stage.GetPrimAtPath(p).IsValid()]

    omni.timeline.get_timeline_interface().play()

    def on_update(event):
        if not omni.timeline.get_timeline_interface().is_playing():
            return
        ctrl.step(float(event.payload.get('dt', 1.0 / 60.0)))
        ctrl.apply(stage)

    sub = app.get_update_event_stream().create_subscription_to_pop(
        on_update, name='rgb_scene_cart')
    globals()['_cart_sub'] = sub  # Keep subscription alive

    os.makedirs(LOG_DIR, exist_ok=True)
    report = {
        'scene': cfg['scene'], 'version': cfg['version'], 'loaded': True,
        'missing_prims': missing, 'camera_graph': camera_ok,
        'robot_pose': pose, 'cart_reset': {'phase': cfg['cart'].get('phase', 0.0),
                                            'state': ctrl.state, 'x': ctrl.x},
        'sim_time_at_ready': sim_time(),
    }
    with open(os.path.join(LOG_DIR, 'scene_rgb_load.json'), 'w') as fh:
        json.dump(report, fh, indent=2, ensure_ascii=False)
    print('SCENE_READY', json.dumps(report, ensure_ascii=False), flush=True)


asyncio.ensure_future(boot())
