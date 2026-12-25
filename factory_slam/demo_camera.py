#!/usr/bin/env python3
"""Sim-internal demo camera + file-triggered GIF/MP4 recording (2026-10-12).

Enabled by FACTORY_DEMO_DIR. When that variable is unset this module does
nothing, so the existing chain behaviour is unchanged.

Why in-sim (not x11grab): the desktop recording showed GNOME panels, Isaac
Stage/Property panes and a robot only a few dozen pixels wide.  Here we define a
camera prim inside the stage, drive it as a chase 3/4 view of the robot, and pull
frames straight from a Replicator render product.

Trigger protocol (file based, so recording is decoupled from "did this run
succeed")::

    $FACTORY_DEMO_DIR/rec.on     exists  -> append a frame every N sim steps
    rec.on removed, frames exist -> write <tag>.gif + <tag>.mp4, touch rec.done

The harness touches rec.on right before the planner starts and removes it once
the planner returns; the round's summary then decides whether we keep the file.

Env knobs
    FACTORY_DEMO_DIR      output/trigger dir (unset => module disabled)
    FACTORY_DEMO_TAG      output basename (default "demo")
    FACTORY_DEMO_EVERY    capture every N sim frames (default 8)
    FACTORY_DEMO_RES      "WxH" (default 960x720)
    FACTORY_DEMO_FPS      mp4 fps (default 14)
    FACTORY_DEMO_BACK/SIDE/UP  chase-cam offset in robot frame (m)
    FACTORY_DEMO_LOOKAHEAD     look-at point ahead of the robot (m)
"""
from __future__ import annotations

import math
import os

import omni.kit.app
import omni.timeline
import omni.usd

ROBOT = '/World/jetbot/chassis'
CAM_PATH = '/World/DemoCam'

_DIR = os.environ.get('FACTORY_DEMO_DIR', '')
_TAG = os.environ.get('FACTORY_DEMO_TAG', 'demo')
_EVERY = max(1, int(os.environ.get('FACTORY_DEMO_EVERY', '30')))
_RES = os.environ.get('FACTORY_DEMO_RES', '640x480')
_FPS = float(os.environ.get('FACTORY_DEMO_FPS', '14'))
# Fixed world offset (follows translation with fixed orientation), more stable than body-frame chasing; room remains visible.
_OFF_X = float(os.environ.get('FACTORY_DEMO_OFF_X', '-1.15'))
_OFF_Y = float(os.environ.get('FACTORY_DEMO_OFF_Y', '-1.35'))
_OFF_Z = float(os.environ.get('FACTORY_DEMO_OFF_Z', '2.9'))
_AIM_Z = float(os.environ.get('FACTORY_DEMO_AIM_Z', '0.25'))

_state = {'sub': None, 'rgb': None, 'product': None, 'frames': [], 'n': 0,
          'lights': False, 'warned_black': False}


def _log(msg):
    print(f'FACTORY_DEMO: {msg}', flush=True)


def _quat_from_matrix(m):
    """3x3 rotation matrix -> quaternion (w, x, y, z)."""
    tr = m[0][0] + m[1][1] + m[2][2]
    if tr > 0:
        s = math.sqrt(tr + 1.0) * 2.0
        return (0.25 * s, (m[2][1] - m[1][2]) / s,
                (m[0][2] - m[2][0]) / s, (m[1][0] - m[0][1]) / s)
    if m[0][0] > m[1][1] and m[0][0] > m[2][2]:
        s = math.sqrt(1.0 + m[0][0] - m[1][1] - m[2][2]) * 2.0
        return ((m[2][1] - m[1][2]) / s, 0.25 * s,
                (m[0][1] + m[1][0]) / s, (m[0][2] + m[2][0]) / s)
    if m[1][1] > m[2][2]:
        s = math.sqrt(1.0 + m[1][1] - m[0][0] - m[2][2]) * 2.0
        return ((m[0][2] - m[2][0]) / s, (m[0][1] + m[1][0]) / s,
                0.25 * s, (m[1][2] + m[2][1]) / s)
    s = math.sqrt(1.0 + m[2][2] - m[0][0] - m[1][1]) * 2.0
    return ((m[1][0] - m[0][1]) / s, (m[0][2] + m[2][0]) / s,
            (m[1][2] + m[2][1]) / s, 0.25 * s)


def _look_at(eye, target):
    """USD camera looks down -Z with +Y up -> quaternion for eye->target."""
    fx, fy, fz = (target[0] - eye[0], target[1] - eye[1], target[2] - eye[2])
    n = math.sqrt(fx * fx + fy * fy + fz * fz) or 1.0
    fx, fy, fz = fx / n, fy / n, fz / n
    zx, zy, zz = -fx, -fy, -fz               # camera +Z is backwards
    ux, uy, uz = 0.0, 0.0, 1.0               # world up
    xx = uy * zz - uz * zy
    xy = uz * zx - ux * zz
    xz = ux * zy - uy * zx
    xn = math.sqrt(xx * xx + xy * xy + xz * xz) or 1.0
    xx, xy, xz = xx / xn, xy / xn, xz / xn
    yx = zy * xz - zz * xy
    yy = zz * xx - zx * xz
    yz = zx * xy - zy * xx
    return _quat_from_matrix([[xx, yx, zx], [xy, yy, zy], [xz, yz, zz]])


def _robot_pose(stage):
    """World (x, y, z, yaw) of the robot chassis."""
    from pxr import UsdGeom
    prim = stage.GetPrimAtPath(ROBOT)
    if not prim or not prim.IsValid():
        return None
    m = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(0)
    t = m.ExtractTranslation()
    yaw = math.atan2(m[1][0], m[0][0])
    return (float(t[0]), float(t[1]), float(t[2]), yaw)


def _ensure_lights(stage):
    """Runtime-only lights (never written back to the teammate's usd)."""
    from pxr import UsdLux, UsdGeom
    if _state['lights']:
        return
    dome = UsdLux.DomeLight.Define(stage, '/World/DemoDomeLight')
    dome.CreateIntensityAttr(320.0)
    dome.CreateColorAttr((1.0, 1.0, 1.0))
    dist = UsdLux.DistantLight.Define(stage, '/World/DemoDistantLight')
    dist.CreateIntensityAttr(420.0)
    dist.CreateAngleAttr(1.0)
    UsdGeom.Xformable(dist.GetPrim()).AddRotateXYZOp().Set((-45.0, 0.0, 30.0))
    _state['lights'] = True
    _log('added runtime DomeLight + DistantLight (off-screen camera was dark)')


def _ensure_marker(stage):
    """Add a bright sphere on top of the robot for demos (created at runtime, not written back to USD)."""
    from pxr import UsdGeom, Gf
    if _state.get('marker'):
        return
    sph = UsdGeom.Sphere.Define(stage, '/World/DemoRobotMarker')
    sph.CreateRadiusAttr(0.07)
    sph.CreateDisplayColorAttr([Gf.Vec3f(1.0, 0.15, 0.05)])
    UsdGeom.Xformable(sph.GetPrim()).AddTranslateOp()
    _state['marker'] = True


def _update_marker(stage, pose):
    from pxr import UsdGeom, Gf
    prim = stage.GetPrimAtPath('/World/DemoRobotMarker')
    if not prim or not prim.IsValid():
        return
    xf = UsdGeom.Xformable(prim)
    ops = xf.GetOrderedXformOps()
    if ops:
        ops[0].Set(Gf.Vec3d(pose[0], pose[1], pose[2] + 0.30))


def _update_camera(stage):
    from pxr import Gf, UsdGeom
    pose = _robot_pose(stage)
    if pose is None:
        return
    x, y, z, yaw = pose
    _ensure_marker(stage)
    _update_marker(stage, pose)
    # Fixed world-offset following: eye = robot + constant offset; target just above robot.
    eye = (x + _OFF_X, y + _OFF_Y, z + _OFF_Z)
    target = (x, y, z + _AIM_Z)
    q = _look_at(eye, target)
    prim = stage.GetPrimAtPath(CAM_PATH)
    xf = UsdGeom.Xformable(prim)
    ops = xf.GetOrderedXformOps()
    if len(ops) < 2:
        xf.ClearXformOpOrder()
        xf.AddTranslateOp().Set(Gf.Vec3d(*eye))
        xf.AddOrientOp().Set(Gf.Quatf(q[0], Gf.Vec3f(q[1], q[2], q[3])))
    else:
        ops[0].Set(Gf.Vec3d(*eye))
        ops[1].Set(Gf.Quatf(q[0], Gf.Vec3f(q[1], q[2], q[3])))


def _grab():
    data = _state['rgb'].get_data()
    if data is None:
        return None
    import numpy as np
    a = np.asarray(data)
    if a.ndim == 4:
        a = a[0]
    if a.ndim != 3 or a.shape[2] < 3:
        return None
    return a[..., :3].copy()


def _write_outputs(paths):
    """frames -> <tag>.gif + <tag>.mp4 (same frame batch)."""
    import numpy as np
    from PIL import Image
    import imageio
    frames = _state['frames']
    if not frames:
        return
    imgs = [Image.fromarray(np.asarray(f).astype('uint8')) for f in frames]
    gif_path, mp4_path = paths
    # Quantize to 128 colors and share palette; gray industrial scenes compress well, GIF can stay under 10 MB.
    pal = imgs[0].quantize(colors=128, method=Image.MEDIANCUT)
    q = [im.quantize(palette=pal, dither=Image.FLOYDSTEINBERG) for im in imgs]
    q[0].save(gif_path, format='GIF', save_all=True, append_images=q[1:],
              duration=70, loop=0, optimize=True)
    h, w = np.asarray(frames[0]).shape[:2]
    writer = imageio.get_writer(mp4_path, fps=_FPS, codec='libx264',
                                quality=8, macro_block_size=None)
    for f in frames:
        writer.append_data(np.asarray(f).astype('uint8'))
    writer.close()
    _log(f'wrote {gif_path} ({len(frames)} frames, {w}x{h}) and {mp4_path}')


def _on_update(_event):
    if not _DIR:
        return
    p = os.path.join(_DIR, 'demo_camera_ready')
    if not os.path.exists(p):
        try:
            open(p, 'w').write('ok')
        except Exception:
            pass
    timeline = omni.timeline.get_timeline_interface()
    rec_on = os.path.join(_DIR, 'rec.on')
    rec_done = os.path.join(_DIR, 'rec.done')
    if not timeline.is_playing():
        return
    if os.path.exists(rec_on):
        _state['n'] += 1
        if _state['n'] % _EVERY:
            return
        stage = omni.usd.get_context().get_stage()
        _update_camera(stage)
        frame = _grab()
        if frame is None:
            return
        if not _state['frames'] and not _state['warned_black']:
            import numpy as np
            if float(np.asarray(frame).mean()) < 10.0:
                _state['warned_black'] = True
                _ensure_lights(stage)
                return          # drop the dark frame, next one will be lit
        _state['frames'].append(frame)
        return
    if _state['frames']:
        tag = _TAG
        paths = (os.path.join(_DIR, f'{tag}.gif'), os.path.join(_DIR, f'{tag}.mp4'))
        try:
            _write_outputs(paths)
        except Exception as exc:                      # never break the sim
            _log(f'write failed: {exc}')
        _state['frames'] = []
        try:
            open(rec_done, 'w').write('ok')
        except Exception:
            pass


def start(stage=None):
    """Called by load_factory.py after the scene is up."""
    if not _DIR:
        return None
    import omni.replicator.core as rep
    from pxr import UsdGeom
    if stage is None:
        stage = omni.usd.get_context().get_stage()
    os.makedirs(_DIR, exist_ok=True)
    w, h = (int(v) for v in _RES.lower().split('x'))
    cam = UsdGeom.Camera.Define(stage, CAM_PATH)
    cam.CreateFocalLengthAttr(16.0)
    cam.CreateClippingRangeAttr((0.05, 200.0))
    _state['product'] = rep.create.render_product(CAM_PATH, (w, h))
    _state['rgb'] = rep.AnnotatorRegistry.get_annotator('rgb')
    _state['rgb'].attach(_state['product'])
    app = omni.kit.app.get_app()
    _state['sub'] = app.get_update_event_stream().create_subscription_to_pop(
        _on_update, name='factory_demo_camera')
    _log(f'armed: {CAM_PATH} {w}x{h} every {_EVERY} sim frames -> {_DIR}')
    return _state['sub']
