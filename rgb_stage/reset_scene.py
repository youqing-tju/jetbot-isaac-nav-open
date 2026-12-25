#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Reset robot and cart (Isaac --exec, event-driven).

Environment variables:
    RESET_PHASE             initial cart phase 0..1 (default cart.phase in configuration)
    JETBOT_SETTLE_SECONDS   physics settling seconds (default 1.0, excluded from task time)
Output:
    rgb_stage/logs/reset_scene.json
"""
from __future__ import annotations

import asyncio
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import omni.kit.app
import omni.timeline
import omni.usd

from scene_control import CartController, load_config, set_robot_pose
from ros_clock import RosClock

LOG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'logs')
SETTLE_S = float(os.environ.get('JETBOT_SETTLE_SECONDS', '1.0'))
PHASE = float(os.environ['RESET_PHASE']) if 'RESET_PHASE' in os.environ else None


async def main():
    cfg = load_config()
    app = omni.kit.app.get_app()
    tl = omni.timeline.get_timeline_interface()
    for _ in range(20):
        await app.next_update_async()
    ok, err = await omni.usd.get_context().open_stage_async(cfg['scene'])
    if not ok:
        print('SCENE_OPEN_FAILED', err, flush=True)
        os._exit(1)
    for _ in range(60):
        await app.next_update_async()
    stage = omni.usd.get_context().get_stage()

    phase = cfg['cart'].get('phase', 0.0) if PHASE is None else PHASE
    pose = set_robot_pose(stage, cfg)
    ctrl = CartController(cfg).reset(phase)
    ctrl.apply(stage)
    clock = RosClock()
    tl.play()
    t0 = time.time()
    os.makedirs(LOG_DIR, exist_ok=True)

    def on_update(event):
        if not tl.is_playing() or time.time() - t0 < SETTLE_S:
            return
        if clock.now() is None:
            return
        rec = {
            'robot': pose,
            'cart': {'phase': phase, 'state': ctrl.state, 'x': round(ctrl.x, 3),
                     'lane_y': ctrl.lane_y, 'active': ctrl.active},
            'settle_seconds': SETTLE_S,
            'settle_kind': 'physics_stable_wait (excluded from task time)',
            'task_start_sim_time': clock.now() if clock.now() is not None else -1.0,
        }
        with open(os.path.join(LOG_DIR, 'reset_scene.json'), 'w') as fh:
            json.dump(rec, fh, indent=2, ensure_ascii=False)
        print('RESET_DONE', json.dumps(rec, ensure_ascii=False), flush=True)
        os._exit(0)

    globals()['_sub'] = app.get_update_event_stream().create_subscription_to_pop(
        on_update, name='rgb_reset_scene')
    print('RESET_ARMED', flush=True)


asyncio.ensure_future(main())
