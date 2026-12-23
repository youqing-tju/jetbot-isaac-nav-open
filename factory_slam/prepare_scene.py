#!/usr/bin/env python3
"""Derive a SLAM-ready copy of the handover factory scene and audit it.

Run with run_pxr.sh (plain OpenUSD, no simulator boot):

    /home/admin/factory_slam/run_pxr.sh /home/admin/factory_slam/prepare_scene.py

What it does
------------
1. Copies the handover scene /home/admin/factory_scene/factory_dynamic_1.usd to
   /home/admin/factory_slam/factory_slam_1.usd (the handover file is never modified).
2. Applies the fixes that are already documented as required for the ROS 2 / SLAM chain:
   * removes any executing connection on /Graph/ROS_Odom/TFWorld2Odom, so the scene can never
     publish world->odom next to slam_toolbox's map->odom (README fix of the JetBot scene);
   * clears the keyboard ArticulationController target so /cmd_vel is the only wheel command
     source while SLAM runs;
   * removes authored Transform time samples on /World/moving_obstacle_1 so it stays still
     unless the Y-axis motion script is started on purpose (handover document section 4.1/5.1);
   * keeps the RTX LiDAR graph on /point_cloud, frame lidar_link, fullScan=true and keeps the
     duplicate /scan publisher disabled (pointcloud_to_laserscan owns /scan).
3. Audits the derived file: robot/LiDAR prims, factory walls and racks, obstacle pose, ROS
   graph wiring, TF execution connections and the payload path used by the JetBot asset.
4. Writes logs/prepare_scene.json and exits non-zero when a required element is missing.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys

from pxr import Sdf, Usd, UsdGeom

HANDOVER_SCENE = '/home/admin/factory_scene/factory_dynamic_1.usd'
SLAM_SCENE = '/home/admin/factory_slam/factory_slam_1.usd'
REPORT = '/home/admin/factory_slam/logs/prepare_scene.json'

ROBOT = '/World/jetbot'
LIDAR = '/World/jetbot/chassis/lidar/RPLIDAR_S2E'
OBSTACLES = {
    'huojia1': '/World/huojia1',
    'huojia2': '/World/huojia2',
    'moving_obstacle_1': '/World/moving_obstacle_1',
    'qianqiang': '/World/qianqiang',
    'houqiang': '/World/houqiang',
    'youqiang': '/World/youqiang',
    'zuoqiang': '/World/zuoqiang',
}
GRAPHS = {
    'clock': '/Graph/ROS_Clock',
    'odom': '/Graph/ROS_Odom',
    'lidar': '/Graph/ROS_LidarRTX',
    'cmd_vel': '/World/ros2_cmd_vel',
    'keyboard': '/Graphs/differential_controller',
}
TF_WORLD_2_ODOM = '/Graph/ROS_Odom/TFWorld2Odom'
ODOM_2_ROBOT = '/Graph/ROS_Odom/TFOdom2Robot'
PC_PUBLISH = '/Graph/ROS_LidarRTX/PointCloudPublish'
SCAN_PUBLISH = '/Graph/ROS_LidarRTX/LaserScanPublish'
KEYBOARD_CTRL = '/Graphs/differential_controller/ArticulationController'
ROS_CTRL = '/World/ros2_cmd_vel/articulation_controller'


# --------------------------------------------------------------------------- helpers
def authored(attr):
    """Return the authored default value, even when the attribute also has connections."""
    try:
        stack = attr.GetPropertyStack(Usd.TimeCode.Default())
    except Exception:
        return None
    for spec in stack:
        if spec.default is not None:
            return spec.default
    return None


def attr_of(stage, prim_path, name):
    prim = stage.GetPrimAtPath(prim_path)
    return prim.GetAttribute(name) if prim and prim.IsValid() else None


def prim_paths(prim_meta, base, name):
    """Read a references/payload metadata field as Sdf.Path-ish items."""
    if not prim_meta.HasAuthoredMetadata(name):
        return []
    value = prim_meta.GetMetadata(name)
    if value is None:
        return []
    items = value if isinstance(value, (list, tuple)) else [value]
    out = []
    for item in items:
        inner = getattr(item, 'explicitItems', None) or getattr(item, 'addedItems', None)
        if inner:
            out.extend(inner)
        elif item is not None:
            out.append(item)
    return out


def world_bounds(stage, path, time=Usd.TimeCode.Default()):
    prim = stage.GetPrimAtPath(path)
    if not prim or not prim.IsValid():
        return None
    cache = UsdGeom.BBoxCache(time, ['default', 'render'])
    rng = cache.ComputeWorldBound(prim).ComputeAlignedRange()
    if rng.IsEmpty():
        return None
    lo, hi = rng.GetMin(), rng.GetMax()
    return [[round(float(v), 4) for v in lo], [round(float(v), 4) for v in hi]]


def local_translate(stage, path):
    attr = attr_of(stage, path, 'xformOp:translate')
    if attr is None or not attr.HasAuthoredValue():
        return None
    return [round(float(v), 4) for v in attr.Get()]


def time_sampled_ops(stage, path):
    prim = stage.GetPrimAtPath(path)
    if not prim or not prim.IsValid():
        return []
    sampled = []
    for attr in prim.GetAttributes():
        if attr.GetName().startswith('xformOp:'):
            try:
                samples = list(attr.GetTimeSamples())
            except Exception:
                samples = []
            if samples:
                sampled.append({'attr': attr.GetName(), 'samples': len(samples)})
    return sampled


# ------------------------------------------------------------------- fixes on the copy
def remove_tf_world_2_odom_exec(stage, report):
    attr = attr_of(stage, TF_WORLD_2_ODOM, 'inputs:execIn')
    if attr is None:
        report['warnings'].append(f'{TF_WORLD_2_ODOM} missing inputs:execIn')
        return
    conns = list(attr.GetConnections())
    if conns:
        for target in conns:
            attr.RemoveConnection(target)
        report['fixes'].append({'target': TF_WORLD_2_ODOM,
                                'action': 'removed executing connection(s)',
                                'detail': [str(c) for c in conns]})


def clear_keyboard_target(stage, report):
    attr = attr_of(stage, KEYBOARD_CTRL, 'inputs:robotPath')
    if attr is None:
        return
    if (authored(attr) or '') != '':
        report['fixes'].append({'target': KEYBOARD_CTRL, 'action': 'cleared inputs:robotPath',
                                'detail': str(authored(attr))})
        attr.Set('')


def clear_obstacle_time_samples(stage, report):
    for entry in time_sampled_ops(stage, OBSTACLES['moving_obstacle_1']):
        attr = attr_of(stage, OBSTACLES['moving_obstacle_1'], entry['attr'])
        attr.ClearTimeSamples()
        report['fixes'].append({'target': OBSTACLES['moving_obstacle_1'],
                                'action': f"cleared time samples on {entry['attr']}",
                                'detail': entry['samples']})


def keep_lidar_wiring(stage, report):
    expected = [
        (PC_PUBLISH, 'inputs:topicName', '/point_cloud'),
        (PC_PUBLISH, 'inputs:frameId', 'lidar_link'),
        (PC_PUBLISH, 'inputs:fullScan', True),
        (SCAN_PUBLISH, 'inputs:enabled', False),
        (ODOM_2_ROBOT, 'inputs:parentFrameId', 'odom'),
        (ROS_CTRL, 'inputs:robotPath', ROBOT),
    ]
    for path, name, want in expected:
        attr = attr_of(stage, path, name)
        if attr is None:
            report['warnings'].append(f'{path} missing {name}')
            continue
        got = authored(attr)
        if got != want:
            attr.Set(want)
            report['fixes'].append({'target': path, 'action': f'set {name}', 'detail': f'{got!r} -> {want!r}'})


def anchor_asset_paths(stage, out_dir, report):
    """Keep payload/reference paths valid when the copy lives in another directory."""
    for prim in stage.Traverse():
        for field in ('payload', 'references'):
            if not prim.HasAuthoredMetadata(field):
                continue
            value = prim.GetMetadata(field)
            items = value if isinstance(value, (list, tuple)) else [value]
            for item in items:
                asset = getattr(item, 'assetPath', None)
                if asset is None or str(asset) == '':
                    continue
                asset = str(asset)
                resolved = os.path.normpath(os.path.join(out_dir, asset))
                if os.path.isabs(asset) or os.path.exists(resolved):
                    continue
                fallback = os.path.normpath(os.path.join(os.path.dirname(HANDOVER_SCENE), asset))
                if not os.path.exists(fallback):
                    report['errors'].append(f'unresolved asset path on {prim.GetPath()}: {asset}')
                    continue
                new_item = Sdf.Payload(fallback, item.primPath) if field == 'payload' else \
                    Sdf.Reference(fallback, item.primPath)
                if field == 'payload':
                    prim.SetPayload(new_item)
                else:
                    refs = [r for r in items if r is not item]
                    refs.append(new_item)
                    prim.GetReferences().ClearReferences()
                    for ref in refs:
                        prim.GetReferences().AddReference(str(ref.assetPath), ref.primPath)
                report['fixes'].append({'target': str(prim.GetPath()),
                                        'action': f'anchored {field} path', 'detail': fallback})


# ------------------------------------------------------------------------- audit pass
def audit(stage):
    checks = []
    warnings = []
    errors = []

    def check(name, ok, detail):
        checks.append({'check': name, 'ok': bool(ok), 'detail': detail})
        if not ok:
            errors.append(f'{name}: {detail}')

    dp = stage.GetDefaultPrim()
    check('defaultPrim', dp and str(dp.GetPath()) == '/World', str(dp.GetPath()) if dp else None)
    check('metersPerUnit', abs(UsdGeom.GetStageMetersPerUnit(stage) - 1.0) < 1e-9,
          UsdGeom.GetStageMetersPerUnit(stage))
    check('upAxis', UsdGeom.GetStageUpAxis(stage) == 'Z', UsdGeom.GetStageUpAxis(stage))

    robot = stage.GetPrimAtPath(ROBOT)
    check('robot prim', robot and robot.IsValid(), ROBOT)
    check('robot articulation root',
          robot and 'PhysicsArticulationRootAPI' in robot.GetAppliedSchemas(),
          robot.GetAppliedSchemas() if robot else None)
    lidar = stage.GetPrimAtPath(LIDAR)
    check('lidar prim', lidar and lidar.IsValid(), LIDAR)

    for name, path in OBSTACLES.items():
        bounds = world_bounds(stage, path)
        check(f'obstacle {name}', bounds is not None, {'path': path, 'bounds': bounds})

    sampled = time_sampled_ops(stage, OBSTACLES['moving_obstacle_1'])
    check('moving_obstacle_1 static', not sampled, sampled)

    for name, path in GRAPHS.items():
        prim = stage.GetPrimAtPath(path)
        check(f'graph {name}', prim and prim.IsValid(), path)

    tf_exec = attr_of(stage, TF_WORLD_2_ODOM, 'inputs:execIn')
    conns = [str(c) for c in tf_exec.GetConnections()] if tf_exec is not None else []
    check('no world->odom publisher', not conns, conns)

    wiring = {
        'lidar topic': (PC_PUBLISH, 'inputs:topicName', '/point_cloud'),
        'lidar frame': (PC_PUBLISH, 'inputs:frameId', 'lidar_link'),
        'lidar fullScan': (PC_PUBLISH, 'inputs:fullScan', True),
        'duplicate /scan publisher disabled': (SCAN_PUBLISH, 'inputs:enabled', False),
        'odom->robot parent frame': (ODOM_2_ROBOT, 'inputs:parentFrameId', 'odom'),
        'ros cmd_vel owns the robot': (ROS_CTRL, 'inputs:robotPath', ROBOT),
        'keyboard target idle': (KEYBOARD_CTRL, 'inputs:robotPath', None),
    }
    for name, (path, attr_name, want) in wiring.items():
        attr = attr_of(stage, path, attr_name)
        got = authored(attr) if attr is not None else None
        check(name, got == want, {'path': path, 'attr': attr_name, 'want': want, 'got': got})

    # odom child frame decides which robot frame slam_toolbox can use as base_frame.
    child = authored(attr_of(stage, ODOM_2_ROBOT, 'inputs:childFrameId'))
    warnings.append(f'odom->robot child frame is {child!r}; keep slam base_frame consistent')

    # payload/reference resolution
    for prim in stage.Traverse():
        for field in ('payload', 'references'):
            if not prim.HasAuthoredMetadata(field):
                continue
            value = prim.GetMetadata(field)
            items = value if isinstance(value, (list, tuple)) else [value]
            for item in items:
                asset = getattr(item, 'assetPath', None)
                if asset:
                    check(f'asset resolves {prim.GetName()}', os.path.exists(str(asset)), str(asset))

    summary = {
        'robot_translate': local_translate(stage, ROBOT),
        'lidar_translate_from_chassis': local_translate(stage, '/World/jetbot/chassis/lidar'),
        'moving_obstacle_translate': local_translate(stage, OBSTACLES['moving_obstacle_1']),
        'obstacle_bounds': {name: world_bounds(stage, path) for name, path in OBSTACLES.items()},
        'graph_roots': {name: path for name, path in GRAPHS.items()},
        'odom_child_frame': child,
        'odom_parent_frame': authored(attr_of(stage, ODOM_2_ROBOT, 'inputs:parentFrameId')),
    }
    return checks, warnings, errors, summary


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--src', default=HANDOVER_SCENE)
    ap.add_argument('--out', default=SLAM_SCENE)
    ap.add_argument('--report', default=REPORT)
    ap.add_argument('--base-frame', choices=['keep', 'base_link', 'chassis'], default='keep',
                    help='optionally force the frame that Isaac publishes as odom child')
    ap.add_argument('--strict', action='store_true', help='fail on audit errors (default: fail only on missing prims)')
    args = ap.parse_args()

    report = {'source': args.src, 'output': args.out, 'fixes': [], 'warnings': [], 'errors': []}

    stage = Usd.Stage.Open(args.src)
    if stage is None:
        print(f'cannot open {args.src}', file=sys.stderr)
        return 2

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    if os.path.abspath(args.src) != os.path.abspath(args.out):
        stage = None
        shutil.copyfile(args.src, args.out)
    stage = Usd.Stage.Open(args.out)
    session = Usd.Stage.Open(args.out)

    remove_tf_world_2_odom_exec(stage, report)
    clear_keyboard_target(stage, report)
    clear_obstacle_time_samples(stage, report)
    keep_lidar_wiring(stage, report)
    if args.base_frame != 'keep':
        attr = attr_of(stage, ODOM_2_ROBOT, 'inputs:childFrameId')
        if attr is not None and authored(attr) != args.base_frame:
            report['fixes'].append({'target': ODOM_2_ROBOT, 'action': 'set inputs:childFrameId',
                                    'detail': f'{authored(attr)!r} -> {args.base_frame!r}'})
            attr.Set(args.base_frame)
    anchor_asset_paths(stage, os.path.dirname(os.path.abspath(args.out)), report)

    stage.GetRootLayer().Save()
    report['saved'] = stage.GetRootLayer().identifier

    # Re-open from disk so the audit sees exactly what was saved.
    final = Usd.Stage.Open(args.out)
    checks, warnings, errors, summary = audit(final)
    report['checks'] = checks
    report['audit_warnings'] = warnings
    report['audit_errors'] = errors
    report['summary'] = summary
    report['passed'] = not errors

    os.makedirs(os.path.dirname(os.path.abspath(args.report)), exist_ok=True)
    with open(args.report, 'w') as fh:
        json.dump(report, fh, indent=2)

    print(f"source : {report['source']}")
    print(f"output : {report['output']}")
    for fix in report['fixes']:
        print(f"  fix  : {fix['target']} {fix['action']} {fix.get('detail')}")
    for check in checks:
        print(f"  {'OK  ' if check['ok'] else 'FAIL'} : {check['check']}")
    print(json.dumps(summary, indent=2))
    print(f"report : {report['report'] if 'report' in report else args.report}")
    if errors:
        print('AUDIT ERRORS:', *errors, sep='\n  ', file=sys.stderr)
        return 1
    if args.strict and warnings:
        print('AUDIT WARNINGS:', *warnings, sep='\n  ', file=sys.stderr)
        return 1
    print('PASS: factory scene prepared for SLAM.')
    return 0


if __name__ == '__main__':
    sys.exit(main())
