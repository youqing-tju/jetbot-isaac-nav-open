#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build candidate C environment: GRScenes commercial office + JetBot.

Data sources (extracted into an isolated directory, independent of drone assets):
  /opt/jetbot/GRScenes/commercial_scenes/scenes/<ID>_usd/start_result_navigation.usd
  /opt/jetbot/GRScenes/commercial_scenes/models/...
  /opt/jetbot/GRScenes/commercial_scenes/Materials/...

Outputs:
  scenes/c_office_v1.usd         GRScenes office + JetBot + collision + dynamic obstacle
  scenes/c_office_config.json    start/goal / obstacle / topic configuration
  scenes/c_office_build_report.json

Usage::

    bash scenes/run_pxr.sh scenes/build_c_env.py
"""
from __future__ import annotations

import argparse
import json
import math
import os
from collections import deque

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCENES = os.path.join(REPO, 'scenes')
ROBOT_BASE = os.path.join(SCENES, 'robot_only_base.usd')
GRSCENES = os.environ.get('JETBOT_GRSCENES', '/opt/jetbot/GRScenes/commercial_scenes')
SCENE_ID = 'MWF4WLIKTIFZIAABAAAAAEA8'
SCENE_USD = os.path.join(GRSCENES, 'scenes', f'{SCENE_ID}_usd', 'start_result_navigation.usd')
JETBOT_ASSETS = os.environ.get('JETBOT_ASSETS', '/opt/jetbot/assets')
JETBOT_USD = os.path.join(JETBOT_ASSETS, 'Assets/Isaac/4.5/Isaac/Robots/Jetbot/jetbot.usd')

ROBOT_Z = 0.12
GRID = 0.20              # Free-space grid
CLEAR = 0.45             # Minimum center-to-obstacle/wall distance (including robot radius)
ROBOT_ZONE = (0.05, 0.9)  # Furniture collision height interval (m)
LITE_SKIP = {'pen', 'book', 'other', 'keyboard', 'mouse', 'cup', 'bottle', 'plate',
             'pillow', 'person', 'plant', 'decoration', 'picture', 'curtain',
             'clock', 'laptop', 'telephone'}  # Small object categories disabled in lite version


# --------------------------------------------------------------------------- #
# USD utilities
# --------------------------------------------------------------------------- #
def _xform(prim, translate=None, yaw_deg=None, scale=None):
    x = UsdGeom.Xformable(prim)
    x.ClearXformOpOrder()
    if translate is not None:
        x.AddTranslateOp().Set(Gf.Vec3d(*translate))
    if yaw_deg is not None:
        q = Gf.Quatf(math.cos(math.radians(yaw_deg) / 2), 0, 0,
                     math.sin(math.radians(yaw_deg) / 2))
        x.AddOrientOp().Set(q)
    if scale is not None:
        x.AddScaleOp().Set(Gf.Vec3f(*scale))


def _bbox(cache, prim):
    r = cache.ComputeWorldBound(prim).ComputeAlignedRange()
    if r.IsEmpty():
        return None
    return np.array(r.GetMin()), np.array(r.GetMax())


def _add_collision_box(stage, path, mn, mx, invisible=True):
    cube = UsdGeom.Cube.Define(stage, path)
    cube.CreateSizeAttr(2.0)
    center = (mn + mx) / 2.0
    size = np.maximum(mx - mn, 1e-3)
    x = UsdGeom.Xformable(cube)
    x.AddTranslateOp().Set(Gf.Vec3d(*center))
    x.AddScaleOp().Set(Gf.Vec3f(*(size / 2.0)))
    UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
    if invisible:
        UsdGeom.Imageable(cube.GetPrim()).MakeInvisible()
    return cube.GetPrim()


# --------------------------------------------------------------------------- #
# Scene assembly
# --------------------------------------------------------------------------- #
def add_grsences(stage):
    prim = stage.DefinePrim('/World/GRScenes', 'Xform')
    prim.GetReferences().AddReference(SCENE_USD)
    # GRScenes metersPerUnit=0.01 (centimeters); scale to meters
    _xform(prim, translate=(0, 0, 0), scale=(0.01, 0.01, 0.01))
    return prim


def add_robot(stage):
    src = Usd.Stage.Open(ROBOT_BASE)
    src_layer = src.GetRootLayer()
    dst_layer = stage.GetRootLayer()
    for path in ['/World/jetbot', '/World/ros2_cmd_vel', '/Graph', '/Graphs']:
        Sdf.CopySpec(src_layer, path, dst_layer, path)
    prim = stage.GetPrimAtPath('/World/jetbot')
    prim.GetPayloads().ClearPayloads()
    prim.GetPayloads().AddPayload(JETBOT_USD)
    return prim


def base_collisions(stage):
    """Add collision to GRScenes walls/floor/ceiling (105 meshes in Base group)."""
    root = stage.GetPrimAtPath(f'/World/GRScenes/Meshes/Base')
    n = 0
    for prim in Usd.PrimRange(root):
        if prim.GetTypeName() == 'Mesh':
            UsdPhysics.CollisionAPI.Apply(prim)
            n += 1
    return n


def safety_collisions(stage, cache, report):
    """Fallback collision: full floor slab and perimeter walls, avoiding gaps from empty GRScenes meshes."""
    scene = _bbox(cache, stage.GetPrimAtPath('/World/GRScenes/Meshes'))
    if scene is None:
        raise RuntimeError('GRScenes meshes not composed')
    mn, mx = scene
    x0, x1 = float(mn[0]), float(mx[0])
    y0, y1 = float(mn[1]), float(mx[1])
    z1 = float(mx[2])
    # Floor (top z=0)
    _add_collision_box(stage, '/World/Collision/Safety/floor',
                       np.array([x0, y0, -0.10]), np.array([x1, y1, 0.0]))
    # Perimeter walls
    t = 0.20
    _add_collision_box(stage, '/World/Collision/Safety/wall_x0',
                       np.array([x0 - t, y0, -0.1]), np.array([x0, y1, z1]))
    _add_collision_box(stage, '/World/Collision/Safety/wall_x1',
                       np.array([x1, y0, -0.1]), np.array([x1 + t, y1, z1]))
    _add_collision_box(stage, '/World/Collision/Safety/wall_y0',
                       np.array([x0 - t, y0 - t, -0.1]), np.array([x1 + t, y0, z1]))
    _add_collision_box(stage, '/World/Collision/Safety/wall_y1',
                       np.array([x0 - t, y1, -0.1]), np.array([x1 + t, y1 + t, z1]))
    report['safety_colliders'] = 5
    return 5


def furniture_colliders(stage, cache, report, lite=False):
    """Generate invisible collision boxes from furniture bounding boxes, keeping robot-relevant heights."""
    furn = stage.GetPrimAtPath(f'/World/GRScenes/Meshes/Furnitures')
    boxes = 0
    skip = LITE_SKIP if lite else set()
    for cat in furn.GetChildren():
        if cat.GetName() in skip:
            continue
        for model in cat.GetChildren():
            if not model.IsActive():
                continue
            b = _bbox(cache, model)
            if b is None:
                continue
            mn, mx = b
            if mx[2] < ROBOT_ZONE[0] or mn[2] > ROBOT_ZONE[1]:
                continue
            if (mx[0] - mn[0]) > 4.0 and (mx[1] - mn[1]) > 4.0:
                continue
            _add_collision_box(stage, f'/World/Collision/Furniture/box_{boxes:04d}', mn, mx)
            boxes += 1
    report['furniture_collision_boxes'] = boxes
    return boxes


def free_space(cache, stage):
    """Build free grid from furniture and wall bounding boxes, return (bounds, free array)."""
    furn = stage.GetPrimAtPath('/World/GRScenes/Meshes/Furnitures')
    boxes = []
    for cat in furn.GetChildren():
        if LITE_SKIP and cat.GetName() in LITE_SKIP:
            continue
        for model in cat.GetChildren():
            if not model.IsActive():
                continue
            b = _bbox(cache, model)
            if b is None:
                continue
            mn, mx = b
            if mx[2] < ROBOT_ZONE[0] or mn[2] > ROBOT_ZONE[1]:
                continue
            if (mx[0] - mn[0]) > 6.0 and (mx[1] - mn[1]) > 6.0:
                continue
            boxes.append((mn, mx))
    scene = _bbox(cache, stage.GetPrimAtPath('/World/GRScenes/Meshes'))
    if scene is None:
        raise RuntimeError('GRScenes meshes not composed')
    mn, mx = scene
    # Room boundary (0.1 m inset from walls); GRScenes spawn is at lower y
    x0, x1 = float(mn[0]) + 0.1, float(mx[0]) - 0.1
    y0, y1 = float(mn[1]) + 0.1, float(mx[1]) - 0.1
    nx = int((x1 - x0) / GRID) + 1
    ny = int((y1 - y0) / GRID) + 1
    occ = np.zeros((nx, ny), bool)
    for bmn, bmx in boxes:
        i0 = max(0, int((bmn[0] - CLEAR - x0) / GRID))
        i1 = min(nx, int((bmx[0] + CLEAR - x0) / GRID) + 1)
        j0 = max(0, int((bmn[1] - CLEAR - y0) / GRID))
        j1 = min(ny, int((bmx[1] + CLEAR - y0) / GRID) + 1)
        if i1 > i0 and j1 > j0:
            occ[i0:i1, j0:j1] = True
    # Boundary exclusion region
    margin = int(CLEAR / GRID) + 1
    occ[:margin, :] = True
    occ[-margin:, :] = True
    occ[:, :margin] = True
    occ[:, -margin:] = True
    return (x0, y0), occ


def largest_component(occ):
    nx, ny = occ.shape
    seen = np.zeros_like(occ)
    best = []
    for sx in range(nx):
        for sy in range(ny):
            if occ[sx, sy] or seen[sx, sy]:
                continue
            q = deque([(sx, sy)])
            seen[sx, sy] = True
            comp = []
            while q:
                x, y = q.popleft()
                comp.append((x, y))
                for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    a, b = x + dx, y + dy
                    if 0 <= a < nx and 0 <= b < ny and not occ[a, b] and not seen[a, b]:
                        seen[a, b] = True
                        q.append((a, b))
            if len(comp) > len(best):
                best = comp
    return best


DESIGN_START = (4.90, -16.20)
DESIGN_GOAL = (4.20, -1.60)
DESIGN_OBST = (4.60, -9.00)

# S-shaped route across office: south aisle -> left aisle -> middle aisle -> right aisle -> goal.
ROUTE = [(3.20, -14.30), (1.11, -14.30), (1.11, -10.56),
         (1.55, -9.60), (1.55, -8.10), (1.11, -7.06),
         (0.75, -6.20), (0.75, -4.30), (1.11, -3.46), (1.60, -3.46)]
START_XY = ROUTE[0]
GOAL_XY = ROUTE[-1]
OBST_CENTER = (1.11, -10.56)
OBST_AXIS = 'y'
OBST_HALF = 0.50

# Remove chairs blocking the aisle so route passes between workstations (set model prims inactive during build).
REMOVE_TABLES = {
    'model_ddd449a252407545a759d9bbef3b0214_0',   # row y=-12.26, x=1.11
    'model_96550c21fb937808d38820f86cd26224_0',   # row y=-8.86,  x=1.11
    'model_dbeb619217faf7bafc2168ca9320044c_0',   # row y=-5.26,  x=1.11
}

REMOVE_CHAIRS = {
    'model_d61bdc65736d81e7b8ae26eb3f8051f9_0',   # ( 1.48, -14.61)
    'model_e3b3e718c5dfcebda516f6785858568c_0',   # ( 2.35, -14.24)
    'model_c12d62499382cbc09db196f3d702a1d3_0',   # ( 0.53, -14.25)
    'model_92e28ec812057af65d2049e6ea9de431_0',   # ( 1.05, -13.39)
    'model_419b6ed2dea266b989462a418b8f9078_0',   # ( 1.27, -11.13)
    'model_88df5290f6c3b038cbfd3b810f74cb38_0',   # ( 0.57, -10.32)
    'model_99b403af1be0ddb0e7f5a8f467352162_0',   # ( 0.80,  -7.37)
    'model_e1b9cc4ecc1395ac9c38e1e240109f45_0',   # ( 1.05,  -6.39)
    'model_f1ddfb0c4026b1ffd470c3dad4754997_0',   # ( 1.23,  -4.13)
    'model_4ab0b9172841f1b21eca62b45d873732_0',   # (-0.94,  -6.61)
    'model_5d93bd6b6a9441bd513133d794246f6e_0',   # ( 0.79,  -3.00) before goal
    'model_fcc4f1d49c8a2426a2a078d9fe1bce66_0',   # ( 3.15, -13.70) beside start
}


def _snap_free(x, y, pts):
    d = np.linalg.norm(pts - np.array([x, y], dtype=float), axis=1)
    k = int(np.argmin(d))
    return float(pts[k][0]), float(pts[k][1])


def design_start_goal(stage, cache):
    """Snap design coordinates to free grid; return start, goal, heading and connectivity information."""
    (x0, y0), occ = free_space(cache, stage)
    comp = largest_component(occ)
    if not comp:
        raise RuntimeError('no free space found')
    pts = np.array([(x0 + i * GRID, y0 + j * GRID) for i, j in comp])
    start = _snap_free(*DESIGN_START, pts)
    goal = _snap_free(*DESIGN_GOAL, pts)
    if math.dist(start, goal) < 6.0:
        order = np.argsort(pts[:, 1])
        lo, hi = pts[order[0]], pts[order[-1]]
        start, goal = (float(lo[0]), float(lo[1])), (float(hi[0]), float(hi[1]))
    yaw = math.degrees(math.atan2(goal[1] - start[1], goal[0] - start[0]))
    return start, goal, yaw, len(comp), occ.shape, pts


def design_obstacle(stage, cache, pts, start, goal):
    """Place crossing obstacle midway along path; use physical free space between furniture boxes (not robot-inflated clearance)."""
    cx, cy = _snap_free(*DESIGN_OBST, pts)
    boxes = []
    furn = stage.GetPrimAtPath('/World/GRScenes/Meshes/Furnitures')
    for cat in furn.GetChildren():
        if cat.GetName() in LITE_SKIP:
            continue
        for model in cat.GetChildren():
            b = _bbox(cache, model)
            if b is None:
                continue
            mn, mx = b
            if mx[2] < ROBOT_ZONE[0] or mn[2] > 1.0:
                continue
            boxes.append((mn, mx))
    path_yaw = math.degrees(math.atan2(goal[1] - start[1], goal[0] - start[0]))
    if abs(goal[1] - start[1]) >= abs(goal[0] - start[0]):
        axis = 'x'
        free = [x for x in np.arange(cx - 1.6, cx + 1.6, 0.02)
                if not any(mn[1] - 0.10 <= cy <= mx[1] + 0.10 and
                           mn[0] - 0.10 <= x <= mx[0] + 0.10 for mn, mx in boxes)]
    else:
        axis = 'y'
        free = [y for y in np.arange(cy - 1.6, cy + 1.6, 0.02)
                if not any(mn[0] - 0.10 <= cx <= mx[0] + 0.10 and
                           mn[1] - 0.10 <= y <= mx[1] + 0.10 for mn, mx in boxes)]
    if free:
        span = max(free) - min(free)
        half = min(0.8, span / 2 - 0.20)
    else:
        half = 0.5
    half = float(max(0.35, half))
    return (cx, cy), axis, half, path_yaw


def _cube_vis(stage, path, size, center, color, rot=None):
    c = UsdGeom.Cube.Define(stage, path)
    c.CreateSizeAttr(2.0)
    x = UsdGeom.Xformable(c)
    x.AddTranslateOp().Set(Gf.Vec3d(*center))
    if rot:
        x.AddRotateXYZOp().Set(Gf.Vec3f(*rot))
    x.AddScaleOp().Set(Gf.Vec3f(*(np.array(size, dtype=float) / 2)))
    c.CreateDisplayColorAttr([Gf.Vec3f(*color)])
    return c


def add_moving_obstacle(stage, center, axis, half):
    """Service cart (two shelves + four wheels + packages), kinematic back-and-forth motion along crossing axis."""
    path = '/World/moving_obstacle_1'
    root = UsdGeom.Xform.Define(stage, path).GetPrim()
    UsdGeom.Xformable(root).AddTranslateOp().Set(Gf.Vec3d(center[0], center[1], 0.0))
    rb = UsdPhysics.RigidBodyAPI.Apply(root)
    rb.CreateKinematicEnabledAttr(True)

    # Invisible collision body: full cart bounding box
    col = _cube_vis(stage, path + '/collision', (0.62, 0.42, 0.96), (0, 0, 0.48),
                    (0.5, 0.5, 0.5))
    UsdGeom.Imageable(col.GetPrim()).MakeInvisible()
    UsdPhysics.CollisionAPI.Apply(col.GetPrim())

    gray = (0.72, 0.73, 0.76)
    dark = (0.18, 0.19, 0.21)
    orange = (0.86, 0.46, 0.10)
    # Two cart shelves
    _cube_vis(stage, path + '/deck_lower', (0.60, 0.40, 0.03), (0, 0, 0.20), gray)
    _cube_vis(stage, path + '/deck_upper', (0.60, 0.40, 0.03), (0, 0, 0.58), gray)
    # Four uprights
    for i, (px, py) in enumerate([(-0.27, -0.17), (0.27, -0.17), (-0.27, 0.17), (0.27, 0.17)]):
        _cube_vis(stage, f'{path}/post_{i}', (0.03, 0.03, 0.38), (px, py, 0.39), dark)
    # Handle
    _cube_vis(stage, path + '/handle_post_l', (0.03, 0.03, 0.26), (-0.24, -0.19, 0.73), dark)
    _cube_vis(stage, path + '/handle_post_r', (0.03, 0.03, 0.26), (0.24, -0.19, 0.73), dark)
    _cube_vis(stage, path + '/handle_bar', (0.51, 0.03, 0.03), (0, -0.19, 0.86), dark)
    # Package
    _cube_vis(stage, path + '/parcel', (0.24, 0.18, 0.18), (0.10, 0.05, 0.30), orange)
    # Four wheels (cylinders, x axis)
    for i, (wx, wy) in enumerate([(-0.26, -0.14), (0.26, -0.14), (-0.26, 0.14), (0.26, 0.14)]):
        w = UsdGeom.Cylinder.Define(stage, f'{path}/wheel_{i}')
        w.CreateRadiusAttr(0.06)
        w.CreateHeightAttr(0.03)
        w.CreateAxisAttr('Z')
        wx_form = UsdGeom.Xformable(w)
        wx_form.AddTranslateOp().Set(Gf.Vec3d(wx, wy, 0.06))
        wx_form.AddRotateYOp().Set(90.0)
        w.CreateDisplayColorAttr([Gf.Vec3f(*dark)])
    return root, (0.62, 0.42, 0.96)


def add_markers(stage, route, center, axis, half):
    """Floor markers: green start disk, blue goal ring, route segments and obstacle travel line (visualization only)."""
    UsdGeom.Scope.Define(stage, '/World/Markers')
    start, goal = route[0], route[-1]
    yaw0 = math.degrees(math.atan2(route[1][1] - route[0][1], route[1][0] - route[0][0]))

    s = UsdGeom.Cylinder.Define(stage, '/World/Markers/start')
    s.CreateRadiusAttr(0.35)
    s.CreateHeightAttr(0.012)
    s.CreateAxisAttr('Z')
    UsdGeom.Xformable(s).AddTranslateOp().Set(Gf.Vec3d(start[0], start[1], 0.008))
    s.CreateDisplayColorAttr([Gf.Vec3f(0.10, 0.75, 0.25)])

    g = UsdGeom.Cylinder.Define(stage, '/World/Markers/goal_ring')
    g.CreateRadiusAttr(0.42)
    g.CreateHeightAttr(0.012)
    g.CreateAxisAttr('Z')
    UsdGeom.Xformable(g).AddTranslateOp().Set(Gf.Vec3d(goal[0], goal[1], 0.008))
    g.CreateDisplayColorAttr([Gf.Vec3f(0.15, 0.35, 0.95)])
    gi = UsdGeom.Cylinder.Define(stage, '/World/Markers/goal_inner')
    gi.CreateRadiusAttr(0.30)
    gi.CreateHeightAttr(0.014)
    gi.CreateAxisAttr('Z')
    UsdGeom.Xformable(gi).AddTranslateOp().Set(Gf.Vec3d(goal[0], goal[1], 0.010))
    gi.CreateDisplayColorAttr([Gf.Vec3f(0.72, 0.74, 0.78)])

    # Segmented route: thin bar per segment
    for i in range(len(route) - 1):
        ax, ay = route[i]
        bx, by = route[i + 1]
        dist = math.hypot(bx - ax, by - ay)
        seg_yaw = math.degrees(math.atan2(by - ay, bx - ax))
        _cube_vis(stage, f'/World/Markers/route_{i}', (dist, 0.070, 0.008),
                  ((ax + bx) / 2, (ay + by) / 2, 0.008), (0.95, 0.82, 0.25),
                  rot=(0, 0, seg_yaw))
    # Waypoint dots make turns easy to see
    for j, (wx, wy) in enumerate(route[1:-1], 1):
        wp = UsdGeom.Cylinder.Define(stage, f'/World/Markers/waypoint_{j}')
        wp.CreateRadiusAttr(0.16)
        wp.CreateHeightAttr(0.016)
        wp.CreateAxisAttr('Z')
        UsdGeom.Xformable(wp).AddTranslateOp().Set(Gf.Vec3d(wx, wy, 0.010))
        wp.CreateDisplayColorAttr([Gf.Vec3f(0.95, 0.72, 0.10)])

    # Obstacle sweep line
    if axis == 'x':
        _cube_vis(stage, '/World/Markers/obstacle_track', (2 * half, 0.05, 0.006),
                  (center[0], center[1], 0.006), (0.95, 0.45, 0.10))
    else:
        _cube_vis(stage, '/World/Markers/obstacle_track', (0.05, 2 * half, 0.006),
                  (center[0], center[1], 0.006), (0.95, 0.45, 0.10))


def add_visual_camera(stage):
    """Initial interior view: look from south toward workstations and save cameraSettings on stage."""
    eye = (4.20, -17.60, 1.90)
    target = (0.00, -7.00, 0.70)
    cam = UsdGeom.Camera.Define(stage, '/World/VisualCam')
    cam.CreateFocalLengthAttr(20.0)
    cam.CreateHorizontalApertureAttr(20.955)
    cam.CreateVerticalApertureAttr(11.787)
    cam.CreateClippingRangeAttr(Gf.Vec2f(0.05, 1000.0))
    view = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*target), Gf.Vec3d(0, 0, 1))
    x = UsdGeom.Xformable(cam)
    x.ClearXformOpOrder()
    x.AddTransformOp().Set(view.GetInverse())
    stage.GetRootLayer().customLayerData = {
        'cameraSettings': {
            'Perspective': {'position': Gf.Vec3d(*eye), 'target': Gf.Vec3d(*target)},
            'boundCamera': '/OmniverseKit_Persp',
        }
    }
    return eye, target


def remove_furniture(stage, cache):
    """Remove blocking furniture: 3 desks + desktop objects + 8 chairs; return list."""
    furn = stage.GetPrimAtPath('/World/GRScenes/Meshes/Furnitures')
    removed = []
    table_boxes = []

    def _deactivate(prim, cat):
        b = _bbox(cache, prim)
        c = (b[0] + b[1]) / 2 if b is not None else None
        prim.SetActive(False)
        removed.append({'name': prim.GetName(), 'category': cat.GetName(),
                        'xy': [round(float(c[0]), 3), round(float(c[1]), 3)]
                        if c is not None else None})

    for cat in furn.GetChildren():
        for m in cat.GetChildren():
            if m.GetName() in REMOVE_TABLES:
                b = _bbox(cache, m)
                if b is not None:
                    table_boxes.append(b)
                _deactivate(m, cat)

    # Monitors/keyboards/mice/cups etc. whose centers fall inside removed desk bounding boxes
    for cat in furn.GetChildren():
        for m in cat.GetChildren():
            if not m.IsActive():
                continue
            b = _bbox(cache, m)
            if b is None:
                continue
            c = (b[0] + b[1]) / 2
            for mn, mx in table_boxes:
                if (mn[0] - 0.05 <= c[0] <= mx[0] + 0.05 and
                        mn[1] - 0.05 <= c[1] <= mx[1] + 0.05):
                    _deactivate(m, cat)
                    break

    for cat in furn.GetChildren():
        for m in cat.GetChildren():
            if m.IsActive() and m.GetName() in REMOVE_CHAIRS:
                _deactivate(m, cat)
    return removed


def add_static_obstacles(stage):
    """Static obstacles on required route: two boxes forcing robot to detour around them."""
    out = []
    # West of gap 2 (y=-8.86): cardboard box
    box = UsdGeom.Cube.Define(stage, '/World/StaticObstacles/box_gap2')
    box.CreateSizeAttr(2.0)
    x = UsdGeom.Xformable(box)
    x.AddTranslateOp().Set(Gf.Vec3d(0.70, -8.86, 0.275))
    x.AddScaleOp().Set(Gf.Vec3f(0.225, 0.225, 0.275))
    UsdPhysics.CollisionAPI.Apply(box.GetPrim())
    box.CreateDisplayColorAttr([Gf.Vec3f(0.62, 0.45, 0.28)])
    out.append({'name': 'box_gap2', 'type': 'box', 'xy': [0.70, -8.86],
                'size': [0.45, 0.45, 0.55]})
    # East of gap 3 (y=-5.26): trash can (cylinder)
    bin_ = UsdGeom.Cylinder.Define(stage, '/World/StaticObstacles/bin_gap3')
    bin_.CreateRadiusAttr(0.20)
    bin_.CreateHeightAttr(0.62)
    bin_.CreateAxisAttr('Z')
    UsdGeom.Xformable(bin_).AddTranslateOp().Set(Gf.Vec3d(1.45, -5.26, 0.31))
    UsdPhysics.CollisionAPI.Apply(bin_.GetPrim())
    bin_.CreateDisplayColorAttr([Gf.Vec3f(0.28, 0.30, 0.33)])
    out.append({'name': 'bin_gap3', 'type': 'cylinder', 'xy': [1.45, -5.26],
                'size': [0.40, 0.40, 0.62]})
    return out


def build(out_path, lite=False):
    if not os.path.exists(SCENE_USD):
        raise SystemExit(f'GRScenes scene missing: {SCENE_USD}')
    if os.path.exists(out_path):
        os.remove(out_path)
    stage = Usd.Stage.CreateNew(out_path)
    UsdGeom.Xform.Define(stage, '/World')
    add_grsences(stage)
    add_robot(stage)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    stage.SetDefaultPrim(stage.GetPrimAtPath('/World'))

    cache = UsdGeom.BBoxCache(0, ['default', 'render'])
    report = {'scene': out_path, 'grscenes': SCENE_USD, 'scene_id': SCENE_ID,
              'jetbot_usd': JETBOT_USD}
    report['base_collision_meshes'] = base_collisions(stage)
    UsdGeom.Scope.Define(stage, '/World/Collision')
    safety_collisions(stage, cache, report)

    # Remove blocking chairs before generating furniture collision and markers.
    removed = remove_furniture(stage, cache)
    report['removed_furniture'] = removed
    furniture_colliders(stage, cache, report, lite=lite)

    start, goal = START_XY, GOAL_XY
    yaw = math.degrees(math.atan2(goal[1] - start[1], goal[0] - start[0]))
    center, axis, half = OBST_CENTER, OBST_AXIS, OBST_HALF
    prim, size = add_moving_obstacle(stage, center, axis, half)
    report['static_obstacles'] = add_static_obstacles(stage)
    add_markers(stage, ROUTE, center, axis, half)
    eye, target = add_visual_camera(stage)

    if lite:
        deactivated = []
        furn = stage.GetPrimAtPath('/World/GRScenes/Meshes/Furnitures')
        for cat in furn.GetChildren():
            if cat.GetName() in LITE_SKIP:
                cat.SetActive(False)
                deactivated.append(cat.GetName())
        report['lite'] = True
        report['deactivated_categories'] = deactivated

    robot = stage.GetPrimAtPath('/World/jetbot')
    _xform(robot, translate=(start[0], start[1], ROBOT_Z), yaw_deg=yaw, scale=(1, 1, 1))
    report.update({
        'robot_start_xy': [round(v, 3) for v in start],
        'robot_z': ROBOT_Z,
        'robot_yaw_deg': round(yaw, 2),
        'goal_xy': [round(v, 3) for v in goal],
        'route': [[round(v, 3) for v in p] for p in ROUTE],
        'visual_camera': {'eye': list(eye), 'target': list(target)},
        'obstacle': {'prim': prim.GetPath().pathString,
                     'model': 'service_cart',
                     'center_xy': [round(v, 3) for v in center],
                     'size_xyz': [round(v, 3) for v in size],
                     'cross_axis': axis,
                     'half_range_m': round(half, 3),
                     'base_z': 0.0,
                     'path_yaw_deg': round(yaw, 2)},
    })
    stage.GetRootLayer().Save()
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=os.path.join(SCENES, 'c_office_v1.usd'))
    ap.add_argument('--report', default=os.path.join(SCENES, 'c_office_build_report.json'))
    ap.add_argument('--lite', action='store_true', help='Disable small objects to generate lightweight scene')
    args = ap.parse_args()
    rep = build(args.out, lite=args.lite)
    with open(args.report, 'w') as fh:
        json.dump(rep, fh, indent=2, ensure_ascii=False)
    print(json.dumps(rep, indent=2, ensure_ascii=False))
    print('WROTE', args.out)


if __name__ == '__main__':
    main()
