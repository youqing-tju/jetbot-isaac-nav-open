#!/usr/bin/env python3
"""Static three-plan trajectory figure (A/B/C on one map).

Uses the same base map / world annotations / colour convention as
eval/plot_trajectory.py (blue = Nav2 rule, orange = hybrid, green = pure RL),
but reads the CSV that eval/isaac_policy_eval.py writes (t_sim,x,y,yaw; extra
columns are tolerated).

    python3 eval/plot_static_compare.py --out eval/results/static_traj_ABC.png \
        --csv eval/results/isaac_A_static_r1.csv --label nav2 \
        --csv eval/results/isaac_B_static_r1.csv --label hybrid \
        --csv eval/results/isaac_C_static_r1.csv --label e2e
"""
from __future__ import annotations

import argparse
import csv
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, '/home/admin/factory_slam')

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

import verify_map as vm  # noqa: E402
from atomlib.frames import world_to_map  # noqa: E402
from atomlib.mapio import load_map  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STYLE = {'nav2': ('#1e78ff', 'A: Nav2 rule (DWB)'),
         'hybrid': ('#ff8c00', 'B: A* + RL policy'),
         'e2e': ('#00aa3c', 'C: pure RL policy')}


def load_csv(path):
    xs, ys, ts = [], [], []
    with open(path) as fh:
        for row in csv.DictReader(fh):
            xs.append(float(row['x']))
            ys.append(float(row['y']))
            ts.append(float(row['t_sim']))
    return np.array(xs), np.array(ys), np.array(ts)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--csv', action='append', default=[])
    ap.add_argument('--label', action='append', default=[])
    ap.add_argument('--goal', nargs=2, type=float, default=[7.2, 2.3])
    ap.add_argument('--out', required=True)
    args = ap.parse_args()

    gm = load_map(os.path.join(REPO, 'factory_slam', 'maps', 'factory_map_nav.yaml'))
    occ, res, (ox, oy) = gm.occ, gm.resolution, gm.origin
    H, W = occ.shape
    fig, ax = plt.subplots(figsize=(11, 10))
    ax.imshow(occ, cmap='gray_r', origin='lower',
              extent=[ox, ox + W * res, oy, oy + H * res], vmin=0, vmax=1)

    def draw_rect(x0, x1, y0, y1, color, label=None, lw=1.6, ls='-'):
        pts = [world_to_map(x, y)[:2] for x, y in
               [(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)]]
        ax.plot([p[0] for p in pts], [p[1] for p in pts],
                color=color, lw=lw, ls=ls, label=label)

    for name, (x0, x1, y0, y1) in vm.WALLS.items():
        draw_rect(x0, x1, y0, y1, '#2c7fb8', 'walls' if name == 'youqiang' else None)
    for name, (x0, x1, y0, y1) in vm.RACKS.items():
        draw_rect(x0, x1, y0, y1, '#d95f02', 'static racks' if name == 'huojia1' else None, lw=2.4)
    draw_rect(2.5, 3.5, 0.12, 0.62, '#7570b3', 'movable obstacle (home)', lw=1.6)
    draw_rect(2.5, 3.5, -0.5, 1.0, '#e7298a', 'movable y-travel', lw=1.0, ls='--')

    for path, label in zip(args.csv, args.label):
        if not os.path.exists(path):
            print(f'skip missing {path}')
            continue
        xs, ys, ts = load_csv(path)
        if xs.size == 0:
            continue
        color, pretty = STYLE.get(label, ('#333333', label))
        mp = [world_to_map(x, y)[:2] for x, y in zip(xs, ys)]
        ax.plot([p[0] for p in mp], [p[1] for p in mp], color=color, lw=2.2,
                label=f'{pretty}  ({ts[-1] - ts[0]:.0f}s sim)')
        ax.plot(mp[0][0], mp[0][1], 'o', color=color, ms=9)
        ax.plot(mp[-1][0], mp[-1][1], '*', color=color, ms=16)

    gx, gy = world_to_map(*args.goal)[:2]
    ax.plot(gx, gy, 'k*', ms=20, label='goal (7.2, 2.3)')
    ax.set_title('Static three-plan comparison (known map, obstacle at home)')
    ax.set_xlabel('map x [m]')
    ax.set_ylabel('map y [m]')
    ax.set_aspect('equal')
    ax.grid(alpha=0.25)
    ax.legend(loc='upper left', fontsize=9)
    fig.tight_layout()
    fig.savefig(args.out, dpi=140)
    print('wrote', args.out)


if __name__ == '__main__':
    main()
