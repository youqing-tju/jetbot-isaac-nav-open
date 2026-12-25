#!/usr/bin/env python3
"""Run by Isaac Sim via ``--exec``: open the factory SLAM scene and start playing.

Environment variables (set by start_isaac.sh):
  FACTORY_SLAM_SCENE      scene to open (default: /home/admin/factory_slam/factory_slam_1.usd)
  FACTORY_MOVE_OBSTACLE   1 = start the Y-axis motion of /World/moving_obstacle_1
  FACTORY_GEOMETRY_CHECK  1 = cross-check RTX LiDAR points against the factory obstacles

The obstacle motion parameters are taken verbatim from the handover document
(Original factory scene and obstacle setup handoff.md, section 3): X/Z fixed, Y in [-0.5, 1.0] m, 1.0 m/s.
SLAM itself is a static-mapping run, so the obstacle stays still unless the flag is set.
"""
import asyncio
import json
import os

import omni.kit.app
import omni.timeline
import omni.usd

HOME = '/home/admin/factory_slam'
LOG_DIR = os.path.join(HOME, 'logs')
SCENE = os.environ.get('FACTORY_SLAM_SCENE', os.path.join(HOME, 'factory_slam_1.usd'))
MOVE_OBSTACLE = os.environ.get('FACTORY_MOVE_OBSTACLE', '0') == '1'
GEOMETRY_CHECK = os.environ.get('FACTORY_GEOMETRY_CHECK', '1') == '1'

OBSTACLE = '/World/moving_obstacle_1'
Y_MIN, Y_MAX, SPEED = -0.5, 1.0, 1.0

LIDAR_SENSOR = '/World/jetbot/chassis/lidar/RPLIDAR_S2E'
CHECK_PRIMS = {
    'huojia1': '/World/huojia1',
    'huojia2': '/World/huojia2',
    'moving_obstacle_1': OBSTACLE,
    'qianqiang': '/World/qianqiang',
    'houqiang': '/World/houqiang',
    'youqiang': '/World/youqiang',
    'zuoqiang': '/World/zuoqiang',
}

_obstacle_sub = None  # keep the subscription alive for the whole session


def _log(name, payload):
    try:
        os.makedirs(LOG_DIR, exist_ok=True)
        with open(os.path.join(LOG_DIR, name), 'w') as fh:
            json.dump(payload, fh, indent=2)
    except Exception as exc:  # never let diagnostics break the scene
        print(f'FACTORY_SLAM_LOG_FAILED: {name}: {exc}', flush=True)


def start_obstacle_motion():
    """Y-axisback-and-forth motion of the kinematic obstacle, copied from the handover script."""
    global _obstacle_sub
    from pxr import Gf, UsdGeom

    stage = omni.usd.get_context().get_stage()
    prim = stage.GetPrimAtPath(OBSTACLE)
    if not prim.IsValid():
        print(f'FACTORY_SLAM_WARN: obstacle {OBSTACLE} not found, motion not started', flush=True)
        return
    xformable = UsdGeom.Xformable(prim)
    translate_op = next((op for op in xformable.GetOrderedXformOps()
                         if op.GetOpType() == UsdGeom.XformOp.TypeTranslate), None)
    if translate_op is None:
        print('FACTORY_SLAM_WARN: obstacle has no xformOp:translate, motion not started', flush=True)
        return

    state = {'y': 0.0, 'direction': 1}
    pos = translate_op.Get() or Gf.Vec3d(3.0, 0.0, 0.5)
    x, y, z = (float(pos[0]), float(pos[1]), float(pos[2]))
    y = min(max(y, Y_MIN), Y_MAX)
    state['y'] = y

    def move(event):
        timeline = omni.timeline.get_timeline_interface()
        if not timeline.is_playing():
            return
        dt = event.payload.get('dt', 1.0 / 60.0)
        state['y'] += state['direction'] * SPEED * dt
        if state['y'] >= Y_MAX:
            state['y'], state['direction'] = Y_MAX, -1
        elif state['y'] <= Y_MIN:
            state['y'], state['direction'] = Y_MIN, 1
        translate_op.Set(Gf.Vec3d(x, state['y'], z))

    app = omni.kit.app.get_app()
    _obstacle_sub = app.get_update_event_stream().create_subscription_to_pop(
        move, name='factory_slam_moving_obstacle_y')
    print(f'FACTORY_SLAM_OBSTACLE: Y motion armed, X={x:.3f} Z={z:.3f} '
          f'Y=[{Y_MIN}, {Y_MAX}] speed={SPEED} m/s', flush=True)


async def open_scene():
    app = omni.kit.app.get_app()
    for _ in range(30):
        await app.next_update_async()
    ok, error = await omni.usd.get_context().open_stage_async(SCENE)
    if not ok:
        raise RuntimeError(f'factory scene failed to load: {error}')
    for _ in range(60):
        await app.next_update_async()

    stage = omni.usd.get_context().get_stage()
    missing = [path for path in CHECK_PRIMS.values() if not stage.GetPrimAtPath(path).IsValid()]
    if not stage.GetPrimAtPath(LIDAR_SENSOR).IsValid():
        missing.append(LIDAR_SENSOR)
    if missing:
        print(f'FACTORY_SLAM_WARN: missing prims {missing}', flush=True)

    report = {'scene': SCENE, 'loaded': True, 'missing_prims': missing,
              'moving_obstacle_motion': MOVE_OBSTACLE}
    try:
        from pxr import UsdGeom
        for name, path in CHECK_PRIMS.items():
            prim = stage.GetPrimAtPath(path)
            if not prim.IsValid():
                continue
            rng = UsdGeom.BBoxCache(0, ['default', 'render']).ComputeWorldBound(prim).ComputeAlignedRange()
            if not rng.IsEmpty():
                report[name] = [[round(float(v), 4) for v in rng.GetMin()],
                                [round(float(v), 4) for v in rng.GetMax()]]
    except Exception as exc:
        report['bounds_error'] = str(exc)
    _log('isaac_scene.json', report)

    if MOVE_OBSTACLE:
        start_obstacle_motion()

    omni.timeline.get_timeline_interface().play()
    print(f'FACTORY_SLAM_READY: {SCENE} loaded, simulation playing, '
          f'moving_obstacle={"moving" if MOVE_OBSTACLE else "static"}', flush=True)
    return stage


async def geometry_check(stage):
    """RTX LiDAR points vs. the axis-aligned bounds of the factory obstacles."""
    from pxr import Gf, UsdGeom
    import numpy as np
    import omni.replicator.core as rep

    sensor = stage.GetPrimAtPath(LIDAR_SENSOR)
    if not sensor.IsValid():
        return
    for _ in range(90):
        await omni.kit.app.get_app().next_update_async()
    products = [p for p in stage.Traverse()
                if p.GetTypeName() == 'RenderProduct'
                and p.GetRelationship('camera').GetTargets() == [sensor.GetPath()]]
    if not products:
        print('FACTORY_SLAM_GEOMETRY: no RTX render product yet, skipped', flush=True)
        return
    product = str(products[0].GetPath())
    annotator = rep.AnnotatorRegistry.get_annotator('RtxSensorCpuIsaacCreateRTXLidarScanBuffer')
    annotator.attach([product])
    try:
        cache = UsdGeom.BBoxCache(0, ['default', 'render'])
        boxes = {}
        for name, path in CHECK_PRIMS.items():
            prim = stage.GetPrimAtPath(path)
            if prim.IsValid():
                box = cache.ComputeWorldBound(prim).ComputeAlignedBox()
                boxes[name] = (np.array(box.GetMin()), np.array(box.GetMax()))
        for _ in range(120):
            await omni.kit.app.get_app().next_update_async()
            points = annotator.get_data().get('data', np.empty((0, 3)))
            far = [p for p in points if np.linalg.norm(p) > 0.3]
            if len(far) < 10:
                continue
            matrix = UsdGeom.Xformable(sensor).ComputeLocalToWorldTransform(0)
            world = np.array([matrix.Transform(Gf.Vec3d(*map(float, p))) for p in far])
            best = np.full(len(world), np.inf)
            owner = [''] * len(world)
            for name, (lo, hi) in boxes.items():
                outside = np.maximum(np.maximum(lo - world, world - hi), 0)
                distance = np.linalg.norm(outside, axis=1)
                inside = np.all((world >= lo) & (world <= hi), axis=1)
                distance = np.where(inside, np.min(np.minimum(world - lo, hi - world), axis=1), distance)
                closer = distance < best
                best = np.where(closer, distance, best)
                for i in np.nonzero(closer)[0]:
                    owner[i] = name
            result = {
                'points_checked': len(world),
                'median_surface_error_m': round(float(np.median(best)), 4),
                'p95_surface_error_m': round(float(np.percentile(best, 95)), 4),
                'nearest_obstacle_counts': {n: owner.count(n) for n in boxes},
            }
            _log('geometry_check.json', result)
            print(f'FACTORY_SLAM_GEOMETRY: {result}', flush=True)
            return
        print('FACTORY_SLAM_GEOMETRY: not enough LiDAR returns, skipped', flush=True)
    finally:
        annotator.detach([product])


async def main():
    stage = await open_scene()
    if GEOMETRY_CHECK:
        try:
            await geometry_check(stage)
        except Exception as exc:
            print(f'FACTORY_SLAM_GEOMETRY_FAILED: {exc}', flush=True)
    # Demo camera (2026-10-12): enabled only when FACTORY_DEMO_DIR is set, otherwise no impact.
    if os.environ.get('FACTORY_DEMO_DIR'):
        try:
            # --exec does not add the script directory to sys.path, so add it explicitly.
            import sys as _sys
            _here = os.path.dirname(os.path.abspath(__file__))
            if _here not in _sys.path:
                _sys.path.insert(0, _here)
            from demo_camera import start as _demo_camera_start
            _demo_camera_start(stage)
        except Exception as exc:
            print(f'FACTORY_DEMO_CAMERA_FAILED: {exc}', flush=True)


_factory_slam_task = asyncio.ensure_future(main())
