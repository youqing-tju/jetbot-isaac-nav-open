# -*- coding: utf-8 -*-
"""Overlay 1-3 trajectories on the nav map (the three-way comparison figure).

Trajectories are CSVs written by eval/record_trajectory.py: columns
``t_sim, x, y, yaw, v, w, min_scan`` with x/y in the WORLD frame.  They are drawn
on the map through atomlib.frames (world -> map -> pixel).

Colours follow the delivery deck convention: Nav2 rule = blue, hybrid = orange,
pure RL = green.  Start is a circle, the end is a star, the first collision
(min_scan below the robot radius) is a red cross.  When --episode is given, the
episode's obstacle-variant boxes are outlined in red (same generator as the Isaac
bake, rl2d.spawn.obstacle_boxes_for_seed).

    python3 eval/plot_trajectory.py --out out.png \
        --csv results/diag_lr_ur/nav2.csv --label nav2 \
        --csv results/diag_lr_ur/hybrid.csv --label hybrid \
        --episode diag_lr_ur
"""
from __future__ import annotations

import argparse
import csv
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from PIL import Image, ImageDraw

from atomlib import frames
from atomlib.constants import MAP_STEM, ROBOT_RADIUS
from atomlib.mapio import load_map

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STYLE = {
    'nav2': (30, 120, 255),
    'hybrid': (255, 140, 0),
    'e2e': (0, 170, 60),
}
SCALE = 4


def read_csv(path):
    with open(path, newline='', encoding='utf-8') as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        raise SystemExit(f'{path}: empty trajectory')
    cols = {k: np.array([float(r[k]) for r in rows]) for k in rows[0]}
    return cols


def star_points(px, py, r_out=9, r_in=4):
    pts = []
    for i in range(10):
        r = r_out if i % 2 == 0 else r_in
        a = -math.pi / 2 + i * math.pi / 5
        pts.append((px + r * math.cos(a), py + r * math.sin(a)))
    return pts


def plot(csv_specs, out_path, map_yaml=None, boxes=()):
    """csv_specs: list of (csv_path, label).  Returns the output path."""
    grid = load_map(map_yaml or os.path.join(REPO, MAP_STEM + '.yaml'))
    h, w = grid.occ.shape
    rgb = np.full((h, w, 3), 200, dtype=np.uint8)      # outside: light grey
    rgb[grid.occ] = (40, 40, 40)
    rgb[~grid.occ] = (255, 255, 255)
    image = Image.fromarray(np.flipud(rgb), 'RGB').resize(
        (w * SCALE, h * SCALE), Image.NEAREST)
    draw = ImageDraw.Draw(image)

    def to_px(xw, yw):
        xm, ym, _ = frames.world_to_map(xw, yw)
        c, r = grid.world_to_cell(xm, ym)
        return (c * SCALE, image.height - r * SCALE)

    for cx, cy, sx, sy in boxes:
        corners = [(cx - sx / 2, cy - sy / 2), (cx + sx / 2, cy - sy / 2),
                   (cx + sx / 2, cy + sy / 2), (cx - sx / 2, cy + sy / 2)]
        draw.polygon([to_px(*p) for p in corners], outline=(230, 40, 40), width=2)

    for csv_path, label in csv_specs:
        cols = read_csv(csv_path)
        colour = STYLE.get(label, (120, 120, 120))
        pts = [to_px(x, y) for x, y in zip(cols['x'], cols['y'])]
        draw.line(pts, fill=colour, width=3)
        sx, sy = pts[0]
        draw.ellipse([sx - 7, sy - 7, sx + 7, sy + 7], outline=colour, width=3)
        ex, ey = pts[-1]
        draw.polygon(star_points(ex, ey), outline=colour, fill=None, width=2)
        if 'min_scan' in cols:
            hit = np.nonzero(cols['min_scan'] < ROBOT_RADIUS - 0.01)[0]
            if hit.size:
                cxp, cyp = pts[hit[0]]
                draw.line([(cxp - 8, cyp - 8), (cxp + 8, cyp + 8)], fill=(220, 0, 0), width=3)
                draw.line([(cxp - 8, cyp + 8), (cxp + 8, cyp - 8)], fill=(220, 0, 0), width=3)
        draw.text((pts[0][0] + 10, pts[0][1] + 10), label, fill=colour)

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    image.save(out_path)
    return out_path


def episode_boxes(episode_name):
    """Obstacle-variant boxes for an episode from eval/episodes.yaml (world frame)."""
    import yaml
    from rl2d.factory2d import FactoryMap
    from rl2d import spawn
    eps = yaml.safe_load(open(os.path.join(REPO, 'eval', 'episodes.yaml'),
                             encoding='utf-8'))
    entry = next((e for e in eps['episodes'] if e['name'] == episode_name), None)
    if entry is None:
        raise SystemExit(f'episode {episode_name!r} not found in eval/episodes.yaml')
    seed = entry.get('obstacle_seed')
    if seed in (None, 'none'):
        return []
    fmap = FactoryMap.from_yaml(os.path.join(REPO, MAP_STEM + '.yaml'))
    return spawn.obstacle_boxes_for_seed(int(seed), fmap)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--csv', action='append', default=[])
    ap.add_argument('--label', action='append', default=[])
    ap.add_argument('--episode', default=None)
    ap.add_argument('--map', dest='map_yaml', default=None)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    if not args.csv:
        raise SystemExit('at least one --csv is required')
    labels = args.label or [''] * len(args.csv)
    if len(labels) != len(args.csv):
        raise SystemExit('--csv and --label must come in pairs')
    boxes = episode_boxes(args.episode) if args.episode else []
    out = plot(list(zip(args.csv, labels)), args.out, map_yaml=args.map_yaml, boxes=boxes)
    print(f'figure: {out}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
