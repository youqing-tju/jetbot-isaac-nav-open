#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Isaac Sim ``--exec`` loading script: candidate C environment (GRScenes office + JetBot).

Same responsibilities as environment B: verify prims, reset robot, control dynamic obstacles, play and log.
Dynamic obstacle moves along configured x/y axis in a triangle wave; supports runtime pause/resume/reset/phase.

Environment variables
--------
C_SCENE              Scene USD (default scenes/c_office_v1.usd)
C_OBSTACLE_MODE      moving (default) | static
C_OBSTACLE_SPEED     Speed m/s (default 0.5)
C_OBSTACLE_PHASE     Initial phase 0..1 (default 0)
C_OBSTACLE_CTL       Control file (default /tmp/jetbot_c_obstacle_ctl.json)
C_AUTOPLAY           1=autoplay after loading (default 1)
"""
from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from office_nav.paths import REPO as REPO_PATH, DATA_ROOT, DEPLOY_SCENE
from office_nav.simulation import task_runtime as runtime_control
import asyncio
import json
import math
import os

import omni.kit.app
import omni.timeline
import omni.usd

REPO = str(REPO_PATH)
SCENE = os.environ.get('C_SCENE', str(DEPLOY_SCENE))
CFG_PATH = os.path.join(REPO, 'scenes', 'c_office_config.json')
LOG_DIR = str(DATA_ROOT/'logs'/'isaac')
OBSTACLE = '/World/moving_obstacle_1'
ROBOT = '/World/jetbot'
LIDAR = '/World/jetbot/chassis/lidar/RPLIDAR_S2E'
CTL = os.environ.get('C_OBSTACLE_CTL', '/tmp/jetbot_c_obstacle_ctl.json')

MODE = os.environ.get('C_OBSTACLE_MODE', 'moving')
AUTOPLAY = os.environ.get('C_AUTOPLAY', '1') == '1'

CHECK_PRIMS = [
    '/World/GRScenes', '/World/GRScenes/Meshes', '/World/jetbot',
    LIDAR, OBSTACLE, '/World/Collision/Furniture',
]

_cfg = {}
_state = {'x': 4.30, 'state': 'enter', 'timer': 0.0, 'active': True,
          'paused': False, 'speed': 0.7, 'phase': 0.0,
          'ctl_mtime': 0.0, 'frame': 0}
_sub = None


def _load_cfg():
    global _cfg
    try:
        with open(CFG_PATH) as fh:
            _cfg = json.load(fh)
    except Exception as exc:
        print(f'C_CFG_FAILED: {exc}', flush=True)
        _cfg = {}
    return _cfg


def _log(name, payload):
    try:
        os.makedirs(LOG_DIR, exist_ok=True)
        with open(os.path.join(LOG_DIR, name), 'w') as fh:
            json.dump(payload, fh, indent=2, ensure_ascii=False)
    except Exception as exc:
        print(f'C_LOG_FAILED: {name}: {exc}', flush=True)


def _obstacle_params():
    o = _cfg.get('obstacle', {})
    return {
        'size': o.get('size_xyz', [0.62, 0.42, 0.96]),
        'y': float(o.get('lane_y', -10.5)),
        'start_x': float(o.get('start_x', 4.30)),
        'block_x': float(o.get('block_x', 0.60)),
        'exit_x': float(o.get('exit_x', -2.90)),
        'speed': float(o.get('speed_mps', 0.7)),
        'stop_s': float(o.get('stop_s', 8.0)),
        'idle_s': float(o.get('idle_s', 10.0)),
        'base_z': float(o.get('base_z', 0.0)),
        'phase': float(o.get('phase', 0.0)),
        'mode': str(o.get('behavior', 'timeline')),
    }


def _cycle_times(p):
    enter = max(0.1, (p['start_x'] - p['block_x']) / p['speed'])
    exit_ = max(0.1, (p['block_x'] - p['exit_x']) / p['speed'])
    return enter, exit_, enter + p['stop_s'] + exit_ + p['idle_s']


def _apply_phase():
    """Map phase 0..1 to a cycle: enter, stop, exit, wait hidden."""
    p = _obstacle_params()
    enter_t, exit_t, cycle = _cycle_times(p)
    t = (_state['phase'] % 1.0) * cycle
    if t < enter_t:
        _state.update(state='enter', x=p['start_x'] - p['speed'] * t, timer=0.0, active=True)
    elif t < enter_t + p['stop_s']:
        _state.update(state='stop', x=p['block_x'], timer=t - enter_t, active=True)
    elif t < enter_t + p['stop_s'] + exit_t:
        _state.update(state='exit',
                      x=p['block_x'] - p['speed'] * (t - enter_t - p['stop_s']),
                      timer=0.0, active=True)
    else:
        _state.update(state='idle', x=p['exit_x'],
                      timer=t - (enter_t + p['stop_s'] + exit_t), active=False)


def _apply_obstacle(stage=None):
    """Write current state to USD (position + visibility)."""
    from pxr import Gf, UsdGeom
    p = _obstacle_params()
    stage = stage or omni.usd.get_context().get_stage()
    prim = stage.GetPrimAtPath(OBSTACLE)
    if not prim.IsValid():
        return None
    if prim.IsActive() != _state['active']:
        prim.SetActive(_state['active'])
    if not _state['active']:
        return prim
    op = next((o for o in UsdGeom.Xformable(prim).GetOrderedXformOps()
               if o.GetOpType() == UsdGeom.XformOp.TypeTranslate), None)
    if op is not None:
        op.Set(Gf.Vec3d(_state['x'], p['y'], p['base_z']))
    return prim


def _poll_control():
    try:
        mtime = os.path.getmtime(CTL)
    except OSError:
        return
    if mtime == _state['ctl_mtime']:
        return
    _state['ctl_mtime'] = mtime
    try:
        with open(CTL) as fh:
            cmd = json.load(fh)
    except Exception:
        return
    action = str(cmd.get('command', '')).lower()
    if 'paused' in cmd:
        _state['paused'] = bool(cmd['paused'])
    if 'speed' in cmd:
        _state['speed'] = float(cmd['speed'])
        _cfg.setdefault('obstacle', {})['speed_mps'] = _state['speed']
    if 'phase' in cmd:
        _state['phase'] = float(cmd['phase']) % 1.0
        _cfg.setdefault('obstacle', {})['phase'] = _state['phase']
    if action in ('reset', 'set', 'seek'):
        _apply_phase()
        _apply_obstacle()
    print(f'C_OBSTACLE_CTL: {cmd} -> paused={_state["paused"]} '
          f'speed={_state["speed"]} phase={_state["phase"]} state={_state["state"]} '
          f'x={_state["x"]:.2f}', flush=True)


def _on_update(event):
    runtime_control.update(globals())
    _state['frame'] += 1
    if _state['frame'] % 15 == 0:
        _poll_control()
    timeline = omni.timeline.get_timeline_interface()
    if not timeline.is_playing() or _state['paused'] or MODE != 'moving':
        return
    now = runtime_control.simulation_time
    previous = _state.get('sim_time', now)
    _state['sim_time'] = now
    dt = max(0.0, now - previous)
    p = _obstacle_params()
    if _state['state'] == 'enter':
        _state['x'] -= p['speed'] * dt
        if _state['x'] <= p['block_x']:
            _state['x'] = p['block_x']
            _state.update(state='stop', timer=0.0)
            print('C_OBSTACLE: Cart stopped in the aisle (temporary blockage)', flush=True)
    elif _state['state'] == 'stop':
        _state['timer'] += dt
        if _state['timer'] >= p['stop_s']:
            _state.update(state='exit')
            print('C_OBSTACLE: Cart resumes exiting', flush=True)
    elif _state['state'] == 'exit':
        _state['x'] -= p['speed'] * dt
        if _state['x'] <= p['exit_x']:
            _state['x'] = p['exit_x']
            _state.update(state='idle', timer=0.0, active=False)
            print('C_OBSTACLE: Cart exited; waiting for next pass', flush=True)
    elif _state['state'] == 'idle':
        _state['timer'] += dt
        if _state['timer'] >= p['idle_s']:
            _state.update(state='enter', x=p['start_x'], timer=0.0, active=True)
            print('C_OBSTACLE: Cart enters the aisle from the east', flush=True)
    _apply_obstacle()


def _reset_robot(stage):
    from pxr import Gf, UsdGeom
    r = _cfg.get('robot', {})
    xy = r.get('start_xy', [5.039, -9.49])
    z = float(r.get('z', 0.12))
    yaw = math.radians(float(r.get('yaw_deg', 98.75)))
    prim = stage.GetPrimAtPath(ROBOT)
    if not prim.IsValid():
        return {'xy': xy, 'z': z}
    x = UsdGeom.Xformable(prim)
    x.ClearXformOpOrder()
    x.AddTranslateOp().Set(Gf.Vec3d(float(xy[0]), float(xy[1]), z))
    x.AddOrientOp().Set(Gf.Quatf(math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)))
    x.AddScaleOp().Set(Gf.Vec3f(1.0))
    return {'xy': xy, 'z': z, 'yaw_deg': math.degrees(yaw)}


async def boot():
    from pxr import UsdGeom
    _load_cfg()
    _state['speed'] = float(os.environ.get('C_OBSTACLE_SPEED',
                                           _cfg.get('obstacle', {}).get('speed_mps', 0.5)))
    _state['phase'] = float(os.environ.get('C_OBSTACLE_PHASE',
                                           _cfg.get('obstacle', {}).get('phase', 0.0)))

    app = omni.kit.app.get_app()
    for _ in range(30):
        await app.next_update_async()
    ctx = omni.usd.get_context()
    ok, err = await ctx.open_stage_async(SCENE)
    if not ok:
        raise RuntimeError(f'C scene failed to load: {err}')
    for _ in range(60):
        await app.next_update_async()

    stage = ctx.get_stage()
    missing = [p for p in CHECK_PRIMS if not stage.GetPrimAtPath(p).IsValid()]
    pose = _reset_robot(stage)
    from pxr import Gf
    mount = stage.GetPrimAtPath("/World/jetbot/chassis/lidar")
    for op in UsdGeom.Xformable(mount).GetOrderedXformOps():
        if op.GetOpType() == UsdGeom.XformOp.TypeTranslate: op.Set(Gf.Vec3d(0,0,.30))
    runtime_control.configure(globals())

    cache = UsdGeom.BBoxCache(0, ['default', 'render'])
    bounds = {}
    for p in CHECK_PRIMS:
        prim = stage.GetPrimAtPath(p)
        if prim.IsValid():
            r = cache.ComputeWorldBound(prim).ComputeAlignedRange()
            if not r.IsEmpty():
                bounds[p] = [[round(float(v), 3) for v in r.GetMin()],
                             [round(float(v), 3) for v in r.GetMax()]]

    _apply_phase()
    _apply_obstacle(stage)
    try:
        import omni.kit.viewport.utility as vp
        viewport = vp.get_active_viewport()
        if viewport is not None:
            viewport.camera_path = '/World/VisualCam'
            print('C_CAMERA: viewport -> /World/VisualCam', flush=True)
    except Exception as exc:
        print(f'C_CAMERA_SKIP: {exc}', flush=True)
    global _sub
    _sub = app.get_update_event_stream().create_subscription_to_pop(
        _on_update, name='c_office_obstacle_motion')
    if os.environ.get('OFFICE_VIDEO_ENABLE', '0') == '1':
        from office_nav.simulation.video_recorder import start as start_video_recorder
        start_video_recorder(stage)

    report = {'scene': SCENE, 'loaded': True, 'missing_prims': missing,
              'robot_pose': pose, 'obstacle_mode': MODE,
              'obstacle': _obstacle_params(), 'bounds': bounds}
    _log('c_office_load.json', report)
    print(f'C_READY: scene={SCENE} missing={missing} obstacle={MODE}', flush=True)
    if AUTOPLAY:
        omni.timeline.get_timeline_interface().play()
        print('C_PLAYING', flush=True)


asyncio.ensure_future(boot())
