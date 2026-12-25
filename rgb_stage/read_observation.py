#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Minimal observation read example (Isaac --exec, event-driven).

Open frozen scene -> reset robot/cart -> wait for physics settling -> read a set of
RGB + LiDAR + robot pose + simulation time -> write samples/reset_XX/.

Drive with update callbacks to keep Isaac main loop running and simulation time advancing.
Do not use rep.orchestrator.step_async() (pauses timeline, producing zero time and empty LiDAR).

Environment variables:
    JETBOT_PHASES="0.0,0.35,0.5"    initial cart phase for each observation set
    JETBOT_SAMPLE_DIR=...          output directory (default rgb_stage/samples)
    JETBOT_SETTLE_SECONDS=1.0      physics settling wait (simulation seconds)
"""
from __future__ import annotations

import asyncio
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import omni.kit.app
import omni.timeline
import omni.usd

from scene_control import (CartController, load_config, set_robot_pose, sim_time)
from observation_io import ObservationIO
from ros_clock import RosClock

OUT_DIR = os.environ.get('JETBOT_SAMPLE_DIR',
                         os.path.join(os.path.dirname(os.path.abspath(__file__)), 'samples'))
PHASES = [float(x) for x in os.environ.get('JETBOT_PHASES', '0.0,0.35,0.5').split(',') if x.strip()]
SETTLE_S = float(os.environ.get('JETBOT_SETTLE_SECONDS', '1.0'))


def save_rgb(path, rgb):
    try:
        from PIL import Image
        Image.fromarray(rgb[:, :, :3]).save(path)
    except Exception:
        np.save(path + '.npy', rgb)


async def boot():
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
    ctrl = CartController(cfg)
    clock = RosClock()
    print('ROS_CLOCK', clock.now(), flush=True)
    io = ObservationIO(stage, cfg)
    await io.init()
    os.makedirs(OUT_DIR, exist_ok=True)

    records = []
    state = {'i': 0, 'phase': PHASES[0], 'settle_until': 0.0, 'frames': 0,
             'lidar_wait': 0, 'task_start': 0.0, 'started': False}

    def start_sample(i):
        phase = PHASES[i]
        set_robot_pose(stage, cfg)
        ctrl.reset(phase)
        ctrl.apply(stage)
        state['cart_x'] = ctrl.x
        state.update(i=i, phase=phase, settle_until=time.time() + SETTLE_S,
                     lidar_wait=0, started=False, frames=0)

    def finish():
        with open(os.path.join(OUT_DIR, 'observations.json'), 'w') as fh:
            json.dump(records, fh, indent=2, ensure_ascii=False)
        with open(os.path.join(OUT_DIR, 'reset_check.json'), 'w') as fh:
            json.dump({'settle_seconds': SETTLE_S, 'phases': PHASES,
                       'samples': records}, fh, indent=2, ensure_ascii=False)
        print(f'READ_DONE {len(records)} samples -> {OUT_DIR}', flush=True)
        os._exit(0)

    def on_update(event):
        if not tl.is_playing():
            return
        state['frames'] += 1
        now_clock = clock.now()
        if not state['started']:
            if time.time() < state['settle_until'] or state['frames'] < 15:
                return
            state['started'] = True
            state['task_start'] = now_clock if now_clock is not None else -1.0
            state['lidar_wait'] = 0
            return
        obs = io.read_sync()
        if len(obs['lidar']) == 0 and state['lidar_wait'] < 60:
            state['lidar_wait'] += 1
            return
        i = state['i']
        d = os.path.join(OUT_DIR, f'reset_{i + 1:02d}')
        os.makedirs(d, exist_ok=True)
        save_rgb(os.path.join(d, 'rgb.png'), obs['rgb'])
        inten = obs['lidar_intensity']
        np.savez_compressed(os.path.join(d, 'lidar.npz'), points=obs['lidar'],
                            intensity=inten if inten is not None else np.zeros((0,), np.float32))
        rec = {
            'sample_index': i + 1,
            'cart_phase': state['phase'],
            'cart_x_at_reset': round(float(state.get('cart_x', -1)), 3),
            'settle_seconds': SETTLE_S,
            'task_start_sim_time': state['task_start'],
            'observation_sim_time': now_clock if now_clock is not None else -1.0,
            'wall_time': obs['wall_time'],
            'robot': obs['robot'],
            'rgb': {'file': f'{d}/rgb.png', 'width': obs['camera']['width'],
                    'height': obs['camera']['height'], 'encoding': 'RGB8',
                    'frame_id': obs['camera']['frame_id']},
            'lidar': {'file': f'{d}/lidar.npz', 'n_points': int(len(obs['lidar'])),
                      'frame_id': cfg['lidar']['frame_id'], 'units': 'm'},
            'camera_intrinsics': {k: obs['camera'][k] for k in ('fx', 'fy', 'cx', 'cy')},
            'checks': {
                'rgb_nonempty': bool(obs['rgb'].size > 0),
                'rgb_mean': round(float(obs['rgb'].mean()), 2),
                'lidar_points': int(len(obs['lidar'])),
                'lidar_z_all_zero': bool(np.allclose(obs['lidar'][:, 2], 0.0)) if len(obs['lidar']) else None,
                'pose_matches_config': bool(abs(obs['robot']['x'] - cfg['robot']['start_xy'][0]) < 0.05
                                            and abs(obs['robot']['y'] - cfg['robot']['start_xy'][1]) < 0.05
                                            and abs(obs['robot']['yaw_deg'] - cfg['robot']['yaw_deg']) < 1.0),
            },
        }
        with open(os.path.join(d, 'state.json'), 'w') as fh:
            json.dump(rec, fh, indent=2, ensure_ascii=False)
        records.append(rec)
        print(f'READ_OK {i + 1}/{len(PHASES)} phase={state["phase"]} '
              f'rgb={obs["rgb"].shape} lidar={obs["lidar"].shape} '
              f'pose=({obs["robot"]["x"]:.2f},{obs["robot"]["y"]:.2f}) '
              f't={now_clock}', flush=True)
        if i + 1 >= len(PHASES):
            finish()
        else:
            start_sample(i + 1)

    start_sample(0)
    tl.play()
    globals()['_sub'] = app.get_update_event_stream().create_subscription_to_pop(
        on_update, name='rgb_read_observation')
    print('READER_ARMED', flush=True)


asyncio.ensure_future(boot())
