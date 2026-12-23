#!/usr/bin/env python3
"""Derive factory_slam_2_odomfix.usd from factory_slam_1.usd with odom fixes (2026-10-10).

Fixes diagnosed in eval/results/odom_drift_20261010.md (param-level opinions only,
no topology changes; the handover scene is never modified):
  1. differential controller / odometry nodes under /World/ros2_cmd_vel:
     inputs:wheelRadius 0.03 -> 0.0335 (physical collision sphere radius),
     inputs:wheelDistance 0.1125 -> 0.0934 (physical joint track, 0.0467*2).
     All matching attributes under the graph are patched (controller + odom node).
  2. /World/jetbot/caster_material: static/dynamic friction 0.0 -> 0.3.
     Zero friction let the chassis yaw-wobble at startup, encoder-blind.
  3. /World/jetbot/chassis xformOp:orient -> identity (1,0,0,0).
     ROOT CAUSE of the "0.25 m/m drift": the saved scene ships the chassis with a
     -14.5 deg yaw; the odom publisher zeroes at spawn, so every run carries a
     constant heading offset and straight driving accumulates sin(14.5deg)=0.25 m/m
     lateral error. (Patch v1 fixed wheel params only; drift was unchanged, which
     exposed this frame artifact. translate is a designed chassis-vs-root offset
     and is left untouched.)

Run via the factory pxr wrapper (no simulator boot needed):
    bash /home/admin/factory_slam/run_pxr.sh /home/admin/factory_slam/patch_odomfix.py
"""
from pxr import Usd

SRC = '/home/admin/factory_slam/factory_slam_1.usd'
DST = '/home/admin/factory_slam/factory_slam_2_odomfix.usd'
NEW_RADIUS = 0.0335
NEW_TRACK = 0.0934
CASTER_MU = 0.3

stage = Usd.Stage.Open(SRC)
assert stage, f'cannot open {SRC}'

changes = []

# 1) wheel odometry kinematics: patch every controller/odometry node in the graph
graph = stage.GetPrimAtPath('/World/ros2_cmd_vel')
assert graph, 'ros2_cmd_vel graph not found'
stack, n_radius, n_track = [graph], 0, 0
while stack:
    prim = stack.pop()
    for attr in prim.GetAttributes():
        name = attr.GetName()
        if name.startswith('inputs:wheelRadius'):
            old = attr.Get()
            attr.Set(NEW_RADIUS)
            changes.append(f'{prim.GetPath()} :: {name} {old} -> {NEW_RADIUS}')
            n_radius += 1
        elif name.startswith('inputs:wheelDistance'):
            old = attr.Get()
            attr.Set(NEW_TRACK)
            changes.append(f'{prim.GetPath()} :: {name} {old} -> {NEW_TRACK}')
            n_track += 1
    stack.extend(prim.GetChildren())
assert n_radius and n_track, f'controller params not found (radius={n_radius} track={n_track})'

# 2) caster ball friction: 0.0 -> small nonzero, keep combine mode unchanged
#    (UsdPhysics names its material attributes physics:staticFriction etc.)
caster = stage.GetPrimAtPath('/World/jetbot/caster_material')
assert caster, 'caster_material not found'
n_friction = 0
for name in ('physics:staticFriction', 'physics:dynamicFriction', 'staticFriction', 'dynamicFriction'):
    attr = caster.GetAttribute(name)
    if not attr:
        continue
    old = attr.Get()
    attr.Set(CASTER_MU)
    changes.append(f'/World/jetbot/caster_material :: {name} {old} -> {CASTER_MU}')
    n_friction += 1
assert n_friction >= 2, f'caster friction attrs not found (patched {n_friction})'

# 3) spawn heading: reset saved chassis yaw to identity
from pxr import Gf, UsdGeom
chassis = stage.GetPrimAtPath('/World/jetbot/chassis')
assert chassis, 'chassis not found'
xf = UsdGeom.Xformable(chassis)
oriented = False
for op in xf.GetOrderedXformOps():
    if op.GetOpType() == UsdGeom.XformOp.TypeOrient:
        old = op.Get()
        op.Set(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
        changes.append(f'/World/jetbot/chassis :: xformOp:orient {old} -> (1,0,0,0)')
        oriented = True
assert oriented, 'chassis has no orient op'

stage.GetRootLayer().Export(DST)
print('\n'.join(changes))
print(f'written: {DST}')
