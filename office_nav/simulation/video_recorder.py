"""Opt-in Isaac-internal camera and streaming MP4 recorder for Office runs."""
from __future__ import annotations

import csv
import json
import math
import os
from pathlib import Path

import cv2
import numpy as np
import omni.kit.app
import omni.timeline
import omni.usd

from office_nav.simulation import task_runtime
from office_nav.simulation.video_control import read_status


ROBOT = '/World/jetbot/chassis'
CAMERA_PATH = '/World/OfficeRecordCam'
OVERVIEW_CAMERA_PATH = '/World/OfficeRouteOverviewCam'
DEFAULT_CONTROL = Path(os.environ.get('OFFICE_VIDEO_CONTROL', '/tmp/office_video_control.json'))
DEFAULT_STATUS = Path(os.environ.get('OFFICE_VIDEO_STATUS', '/tmp/office_video_status.json'))

_state = {
    'enabled': os.environ.get('OFFICE_VIDEO_ENABLE', '0') == '1',
    'sub': None,
    'annotator': None,
    'product': None,
    'overview_annotator': None,
    'overview_product': None,
    'run_id': None,
    'output_dir': None,
    'writer': None,
    'csv': None,
    'frames': 0,
    'last_sim': None,
    'last_control_id': None,
    'recording': False,
    'last_error': None,
    'width': 960,
    'height': 720,
    'fps': 10.0,
}


def _log(message):
    print(f'OFFICE_VIDEO: {message}', flush=True)


def _atomic_status(**updates):
    _state.update(updates)
    body = {key: _state[key] for key in (
        'run_id', 'output_dir', 'frames', 'last_sim', 'recording', 'last_error',
        'width', 'height', 'fps')}
    body['ready'] = body['frames'] > 0 and body['last_error'] is None
    body['done'] = False
    path = Path(os.environ.get('OFFICE_VIDEO_STATUS', str(DEFAULT_STATUS)))
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(body), encoding='utf-8')
    os.replace(tmp, path)


def _pose(stage):
    from pxr import UsdGeom
    prim = stage.GetPrimAtPath(ROBOT)
    if not prim or not prim.IsValid():
        return None
    matrix = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(0)
    translation = matrix.ExtractTranslation()
    return float(translation[0]), float(translation[1]), float(translation[2])


def _quat_from_matrix(matrix):
    trace = matrix[0][0] + matrix[1][1] + matrix[2][2]
    if trace > 0:
        scale = math.sqrt(trace+1.0) * 2
        return (0.25*scale, (matrix[2][1]-matrix[1][2])/scale,
                (matrix[0][2]-matrix[2][0])/scale, (matrix[1][0]-matrix[0][1])/scale)
    if matrix[0][0] > matrix[1][1] and matrix[0][0] > matrix[2][2]:
        scale = math.sqrt(1.0+matrix[0][0]-matrix[1][1]-matrix[2][2]) * 2
        return ((matrix[2][1]-matrix[1][2])/scale, 0.25*scale,
                (matrix[0][1]+matrix[1][0])/scale, (matrix[0][2]+matrix[2][0])/scale)
    if matrix[1][1] > matrix[2][2]:
        scale = math.sqrt(1.0+matrix[1][1]-matrix[0][0]-matrix[2][2]) * 2
        return ((matrix[0][2]-matrix[2][0])/scale, (matrix[0][1]+matrix[1][0])/scale,
                0.25*scale, (matrix[1][2]+matrix[2][1])/scale)
    scale = math.sqrt(1.0+matrix[2][2]-matrix[0][0]-matrix[1][1]) * 2
    return ((matrix[1][0]-matrix[0][1])/scale, (matrix[0][2]+matrix[2][0])/scale,
            (matrix[1][2]+matrix[2][1])/scale, 0.25*scale)


def _look_at(eye, target):
    forward = np.asarray(target, dtype=float)-np.asarray(eye, dtype=float)
    forward /= np.linalg.norm(forward) or 1.0
    back = -forward
    right = np.cross([0., 0., 1.], back)
    right /= np.linalg.norm(right) or 1.0
    up = np.cross(back, right)
    return _quat_from_matrix([[right[0], up[0], back[0]],
                              [right[1], up[1], back[1]],
                              [right[2], up[2], back[2]]])


def _update_camera(stage):
    from pxr import Gf, UsdGeom
    pose = _pose(stage)
    if pose is None:
        return
    x, y, z = pose
    eye = (x-1.35, y-1.75, max(z+2.55, 2.7))
    target = (x, y+0.65, 0.18)
    camera = UsdGeom.Xformable(stage.GetPrimAtPath(CAMERA_PATH))
    camera.ClearXformOpOrder()
    camera.AddTranslateOp().Set(Gf.Vec3d(*eye))
    camera.AddOrientOp().Set(Gf.Quatf(*_look_at(eye, target)))


def _overview_camera(stage):
    from pxr import Gf, UsdGeom
    camera = UsdGeom.Camera.Define(stage, OVERVIEW_CAMERA_PATH)
    camera.CreateFocalLengthAttr(14.0)
    camera.CreateClippingRangeAttr((0.05, 200.0))
    eye = (8.5, -20.5, 10.5)
    target = (1.1, -8.4, 0.15)
    xform = UsdGeom.Xformable(camera)
    xform.ClearXformOpOrder()
    xform.AddTranslateOp().Set(Gf.Vec3d(*eye))
    xform.AddOrientOp().Set(Gf.Quatf(*_look_at(eye,target)))


def _ensure_lights(stage):
    from pxr import UsdGeom, UsdLux
    if stage.GetPrimAtPath('/World/OfficeVideoDome').IsValid():
        return
    dome = UsdLux.DomeLight.Define(stage, '/World/OfficeVideoDome')
    dome.CreateIntensityAttr(260.0)
    distant = UsdLux.DistantLight.Define(stage, '/World/OfficeVideoDistant')
    distant.CreateIntensityAttr(380.0)
    distant.CreateAngleAttr(1.0)
    UsdGeom.Xformable(distant.GetPrim()).AddRotateXYZOp().Set((-45.0, 0.0, 30.0))


def _update_target(stage):
    from pxr import Gf, UsdGeom
    task = task_runtime.state.get('task') or {}
    if 'goal_x' not in task or 'goal_y' not in task:
        return
    prim = stage.GetPrimAtPath('/World/OfficeVideoGoal')
    if not prim.IsValid():
        target = UsdGeom.Cylinder.Define(stage, '/World/OfficeVideoGoal')
        target.CreateRadiusAttr(0.13)
        target.CreateHeightAttr(0.012)
        target.CreateDisplayColorAttr([(0.10, 0.90, 0.30)])
    xform = UsdGeom.Xformable(stage.GetPrimAtPath('/World/OfficeVideoGoal'))
    if not xform.GetOrderedXformOps():
        xform.AddTranslateOp()
    xform.GetOrderedXformOps()[0].Set(Gf.Vec3d(float(task['goal_x']), float(task['goal_y']), 0.012))


def _stop_recording(error=None, done=False):
    if _state['csv'] is not None:
        _state['csv'].close()
        _state['csv'] = None
    if _state['writer'] is not None:
        _state['writer'].release()
        _state['writer'] = None
    _atomic_status(recording=False, last_error=error)
    if done:
        status_path = Path(os.environ.get('OFFICE_VIDEO_STATUS', str(DEFAULT_STATUS)))
        body = read_status(status_path)
        body['done'] = True
        tmp = status_path.with_suffix(status_path.suffix+'.tmp')
        tmp.write_text(json.dumps(body), encoding='utf-8')
        os.replace(tmp, status_path)
    _log(f'stopped run={_state["run_id"]} frames={_state["frames"]} error={error}')


def _start_recording(command):
    _stop_recording()
    output = Path(command['output_dir'])
    output.mkdir(parents=True, exist_ok=True)
    _state.update(run_id=command['run_id'], output_dir=str(output), frames=0,
                  last_sim=None, recording=True, last_error=None)
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(str(output/'raw.mp4'), fourcc, _state['fps'],
                             (_state['width'], _state['height']))
    if not writer.isOpened():
        _stop_recording(error='VideoWriter failed to open raw.mp4', done=True)
        return
    csv_file = (output/'frames.csv').open('w', newline='', encoding='utf-8')
    csv_writer = csv.writer(csv_file)
    csv_writer.writerow(['frame_index', 'sim_time', 'wall_monotonic', 'dropped_after_previous'])
    _state['writer'] = writer
    _state['csv'] = csv_file
    _state['_csv_writer'] = csv_writer
    _atomic_status(recording=True, last_error=None)
    _log(f'start run={_state["run_id"]} output={output}')


def _poll_control():
    control_path = Path(os.environ.get('OFFICE_VIDEO_CONTROL', str(DEFAULT_CONTROL)))
    try:
        command = json.loads(control_path.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return
    if command.get('command_id') == _state['last_control_id']:
        return
    _state['last_control_id'] = command.get('command_id')
    if command.get('command') == 'prepare':
        _start_recording(command)
    elif command.get('command') == 'stop' and command.get('run_id') == _state['run_id']:
        _stop_recording(done=True)


def _grab_one(annotator, width, height):
    if annotator is None:
        return None
    data = annotator.get_data()
    if isinstance(data, dict):
        data = data.get('data')
    if data is None:
        return None
    rgb = np.asarray(data)
    if rgb.ndim == 4:
        rgb = rgb[0]
    if rgb.ndim != 3 or rgb.shape[0] != height or rgb.shape[1] != width:
        if _state.get('_grab_debug_count', 0) < 3:
            _state['_grab_debug_count'] = _state.get('_grab_debug_count', 0)+1
            _log(f'frame rejected shape={rgb.shape} dtype={rgb.dtype}')
        return None
    rgb = rgb[..., :3]
    mean = float(rgb.mean())
    if rgb.shape != (height, width, 3) or mean < 3.0:
        if _state.get('_grab_debug_count', 0) < 3:
            _state['_grab_debug_count'] = _state.get('_grab_debug_count', 0)+1
            _log(f'frame rejected shape={rgb.shape} mean={mean:.3f}')
        if mean < 3.0:
            _ensure_lights(omni.usd.get_context().get_stage())
        return None
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def _grab():
    frame = _grab_one(_state['annotator'], _state['width'], _state['height'])
    overview = _grab_one(_state['overview_annotator'], _state['overview_width'], _state['overview_height'])
    if frame is None or overview is None:
        return None
    pip_width = 360
    pip_height = round(pip_width*overview.shape[0]/overview.shape[1])
    pip = cv2.resize(overview, (pip_width, pip_height), interpolation=cv2.INTER_AREA)
    x0 = frame.shape[1]-pip_width-16
    y0 = frame.shape[0]-pip_height-16
    cv2.rectangle(frame, (x0-4, y0-4), (x0+pip_width+4, y0+pip_height+4), (15, 15, 15), -1)
    frame[y0:y0+pip_height, x0:x0+pip_width] = pip
    cv2.putText(frame, 'FULL ROUTE OVERVIEW', (x0+8, y0+24),
                cv2.FONT_HERSHEY_SIMPLEX, .62, (255,255,255), 2, cv2.LINE_AA)
    return frame


def _capture(sim_time):
    if not _state['recording'] or _state['writer'] is None:
        return
    period = 1.0/_state['fps']
    if _state['last_sim'] is not None and sim_time-_state['last_sim'] < period*.8:
        return
    frame = _grab()
    if frame is None:
        return
    dropped = 0 if _state['last_sim'] is None else max(0, round((sim_time-_state['last_sim'])/period)-1)
    _state['writer'].write(frame)
    _state['_csv_writer'].writerow([_state['frames'], f'{sim_time:.9f}',
                                    f'{__import__("time").monotonic():.9f}', dropped])
    _state['csv'].flush()
    _state['frames'] += 1
    _state['last_sim'] = sim_time
    if _state['frames'] == 1 or _state['frames'] % 5 == 0:
        _atomic_status()


def _on_update(_event):
    _state['_poll_counter'] = _state.get('_poll_counter', 0)+1
    if _state['_poll_counter'] % 10 == 0:
        _poll_control()
    timeline = omni.timeline.get_timeline_interface()
    if not timeline.is_playing():
        return
    stage = omni.usd.get_context().get_stage()
    if _state['recording']:
        _update_camera(stage)
        _update_target(stage)
    _capture(task_runtime.simulation_time)


def start(stage=None):
    """Arm the recorder; all output remains disabled unless explicitly enabled."""
    if not _state['enabled']:
        return None
    from pxr import UsdGeom
    import omni.replicator.core as rep
    if stage is None:
        stage = omni.usd.get_context().get_stage()
    _state['width'] = int(os.environ.get('OFFICE_VIDEO_WIDTH', '960'))
    _state['height'] = int(os.environ.get('OFFICE_VIDEO_HEIGHT', '720'))
    _state['overview_width'] = int(os.environ.get('OFFICE_VIDEO_OVERVIEW_WIDTH', '480'))
    _state['overview_height'] = int(os.environ.get('OFFICE_VIDEO_OVERVIEW_HEIGHT', '360'))
    _state['fps'] = float(os.environ.get('OFFICE_VIDEO_FPS', '10'))
    _ensure_lights(stage)
    camera = UsdGeom.Camera.Define(stage, CAMERA_PATH)
    camera.CreateFocalLengthAttr(18.0)
    camera.CreateClippingRangeAttr((0.05, 200.0))
    _update_camera(stage)
    _state['product'] = rep.create.render_product(CAMERA_PATH, (_state['width'], _state['height']))
    _state['annotator'] = rep.AnnotatorRegistry.get_annotator('rgb')
    _state['annotator'].attach(_state['product'])
    _overview_camera(stage)
    _state['overview_product'] = rep.create.render_product(
        OVERVIEW_CAMERA_PATH, (_state['overview_width'], _state['overview_height']))
    _state['overview_annotator'] = rep.AnnotatorRegistry.get_annotator('rgb')
    _state['overview_annotator'].attach(_state['overview_product'])
    app = omni.kit.app.get_app()
    _state['sub'] = app.get_update_event_stream().create_subscription_to_pop(
        _on_update, name='office_video_recorder')
    _atomic_status(done=False, recording=False, last_error=None)
    _log(f'armed {CAMERA_PATH} {_state["width"]}x{_state["height"]}@ {_state["fps"]}fps '
         f'+ overview {OVERVIEW_CAMERA_PATH}')
    return _state['sub']
