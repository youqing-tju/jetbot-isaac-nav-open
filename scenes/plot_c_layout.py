#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Generate annotated candidate C top-down layout (matplotlib, no Isaac runtime).

Output docs/img/c_office_task_layout.png:
  room boundary / furniture footprint / start and goal / path / dynamic obstacle sweep
Run: bash scenes/run_pxr.sh scenes/plot_c_layout.py
"""
from __future__ import annotations

import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['Noto Sans CJK JP', 'Noto Serif CJK JP', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
import numpy as np
from matplotlib.patches import FancyArrowPatch, Rectangle
from pxr import Usd, UsdGeom

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CFG = json.load(open(os.path.join(REPO, 'scenes', 'c_office_config.json')))
SCENE = os.path.join(REPO, 'scenes', 'c_office_lite.usd')
OUT = os.path.join(REPO, 'docs', 'img', 'c_office_route_check_v2.png')

st = Usd.Stage.Open(SCENE)
cache = UsdGeom.BBoxCache(0, ['default'])
furn = st.GetPrimAtPath('/World/GRScenes/Meshes/Furnitures')

boxes = []
for cat in furn.GetChildren():
    for m in cat.GetChildren():
        r = cache.ComputeWorldBound(m).ComputeAlignedRange()
        if r.IsEmpty():
            continue
        mn, mx = np.array(r.GetMin()), np.array(r.GetMax())
        if mx[2] < 0.03 or mn[2] > 1.8:
            continue
        boxes.append((mn, mx))
scene = cache.ComputeWorldBound(st.GetPrimAtPath('/World/GRScenes/Meshes')).ComputeAlignedRange()
x0, y0 = scene.GetMin()[0], scene.GetMin()[1]
x1, y1 = scene.GetMax()[0], scene.GetMax()[1]

start = CFG['robot']['start_xy']
goal = CFG['robot']['goal_xy']
yaw = CFG['robot']['yaw_deg']
route = CFG.get('route') or [start, goal]
removed = CFG.get('removed_furniture', [])
chairs = [r for r in removed if r.get('category') == 'chair']
tables = [r for r in removed if r.get('category') == 'table']
o = CFG['obstacle']
oc = o.get('center_xy', [o.get('block_x', 0.0), o.get('lane_y', -10.5)])
half = float(o.get('half_range_m', 0.0))
axis = o.get('cross_axis', 'x')
size = o['size_xyz']

fig, ax = plt.subplots(figsize=(9, 14))
ax.set_facecolor('#f7f7f9')
ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, facecolor='white',
                       edgecolor='black', linewidth=2, zorder=1))
for mn, mx in boxes:
    ax.add_patch(Rectangle((mn[0], mn[1]), mx[0] - mn[0], mx[1] - mn[1],
                           facecolor='#c9ccd3', edgecolor='none', alpha=0.85, zorder=2))
static = CFG.get('static_obstacles', [])
for idx, ob in enumerate(static):
    sx, sy = ob['xy']
    w, h = ob['size'][0], ob['size'][1]
    ax.add_patch(Rectangle((sx - w / 2, sy - h / 2), w, h, facecolor='#7a5230',
                           edgecolor='black', zorder=6,
                           label='Static obstacles on route' if idx == 0 else None))

xs = [p[0] for p in route]
ys = [p[1] for p in route]
ax.plot(xs, ys, '-', color='#e0a800', linewidth=4.5, zorder=3,
        label='Robot route (yellow polyline)')
for i in range(len(route) - 1):
    ax.annotate('', xy=(route[i+1][0], route[i+1][1]),
                xytext=(route[i][0], route[i][1]),
                arrowprops=dict(arrowstyle='-|>', color='#e0a800', lw=2.2,
                                shrinkA=12, shrinkB=14), zorder=4)
for idx, (wx, wy) in enumerate(route, 1):
    ax.annotate(str(idx), xy=(wx, wy), xytext=(wx + 0.18, wy + 0.18),
                fontsize=9, color='#8a6d00', fontweight='bold', zorder=9)
if chairs:
    rx = [p['xy'][0] for p in chairs if p.get('xy')]
    ry = [p['xy'][1] for p in chairs if p.get('xy')]
    ax.scatter(rx, ry, marker='x', s=90, c='#d62728', linewidths=2.2, zorder=6,
               label=f'Removed chairs ({len(rx)})')
if tables:
    tx = [p['xy'][0] for p in tables if p.get('xy')]
    ty = [p['xy'][1] for p in tables if p.get('xy')]
    ax.scatter(tx, ty, marker='s', s=120, facecolors='white', edgecolors='#d62728',
               linewidths=2.0, zorder=6, label=f'Removed desks ({len(tx)})')

ax.scatter([start[0]], [start[1]], s=260, c='#1faa59', edgecolors='black',
           zorder=5, label='Start')
ax.scatter([goal[0]], [goal[1]], s=260, facecolors='none', edgecolors='#2563eb',
           linewidths=3, zorder=5, label='Goal')

dx = np.cos(np.radians(yaw)) * 0.9
dy = np.sin(np.radians(yaw)) * 0.9
ax.add_patch(FancyArrowPatch((start[0], start[1]), (start[0] + dx, start[1] + dy),
                             arrowstyle='-|>', mutation_scale=20, color='#1faa59',
                             linewidth=2, zorder=6))

behavior = o.get('behavior', 'shuttle')
if behavior == 'timeline':
    sy = float(o.get('lane_y', -10.5))
    sx0, sb, se = float(o['start_x']), float(o['block_x']), float(o['exit_x'])
    ax.plot([sx0, se], [sy, sy], color='#e07b16', linewidth=2.2, alpha=0.75,
            linestyle='--', zorder=4, label='Cart route (obstacle, not robot)')
    ax.add_patch(Rectangle((sb - size[0] / 2, sy - size[1] / 2), size[0], size[1],
                           facecolor='#e07b16', edgecolor='black', zorder=7,
                           label='Cart stop (blocked aisle)'))
    ax.annotate(f'Stopped for {o.get("stop_s", 8):.0f} s', xy=(sb, sy),
                xytext=(sb + 0.35, sy - 0.85), fontsize=9,
                arrowprops=dict(arrowstyle='->', color='#e07b16'),
                bbox=dict(boxstyle='round,pad=0.25', fc='white', ec='#888', alpha=0.9),
                zorder=8)
    oc = [sb, sy]
    half = 0.0
    axis = 'timeline'
else:
    if axis == 'x':
        ax.add_patch(Rectangle((oc[0] - size[0] / 2, oc[1] - size[1] / 2), size[0], size[1],
                               facecolor='#e07b16', edgecolor='black', zorder=7, label='Dynamic obstacle'))
        ax.plot([oc[0] - half, oc[0] + half], [oc[1], oc[1]], color='#e07b16',
                linewidth=3, alpha=0.6, zorder=4, label='Obstacle sweep')
    else:
        ax.add_patch(Rectangle((oc[0] - size[0] / 2, oc[1] - size[1] / 2), size[0], size[1],
                               facecolor='#e07b16', edgecolor='black', zorder=7, label='Dynamic obstacle'))
        ax.plot([oc[0], oc[0]], [oc[1] - half, oc[1] + half], color='#e07b16',
                linewidth=3, alpha=0.6, zorder=4, label='Obstacle sweep')

for name, pt, off in [('Start', start, (0.25, 0.25)), ('Goal', goal, (0.25, 0.25)),
                      ('Obstacle center', oc, (0.25, 0.25))]:
    ax.annotate(f'{name}\n({pt[0]:.2f}, {pt[1]:.2f})', xy=pt,
                xytext=(pt[0] + off[0], pt[1] + off[1]), fontsize=9,
                bbox=dict(boxstyle='round,pad=0.25', fc='white', ec='#888', alpha=0.9),
                zorder=8)

ax.set_xlim(x0 - 0.5, x1 + 0.5)
ax.set_ylim(y0 - 0.5, y1 + 0.5)
ax.set_aspect('equal')
ax.set_xlabel('x [m]')
ax.set_ylabel('y [m]')
ax.grid(True, linestyle=':', alpha=0.5)
ax.set_title('Environment C top view: yellow polyline = robot route, orange dashed line = cart route\n'
             f'Start {start} | Goal {goal} | Cart blockage {oc} (stop {o.get("stop_s",8):.0f} s)',
             fontsize=11)
ax.legend(loc='upper left', fontsize=9)
fig.tight_layout()
os.makedirs(os.path.dirname(OUT), exist_ok=True)
fig.savefig(OUT, dpi=150)
print('WROTE', OUT)
