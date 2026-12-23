#!/usr/bin/env python3
"""Draw a recorded robot trajectory (drive_factory.py --path-csv) on the saved SLAM map.

The trajectory is recorded in the *odom* frame.  The Isaac odom frame is not aligned with the
factory frame and slam_toolbox keeps correcting it, so each sample also carries the map->odom
transform that was live at that moment; the point is placed on the map through it:

    p_map = R(map_odom_yaw) * p_odom + (map_odom_x, map_odom_y)

The ground-truth footprints are in the factory (scene) frame and are placed through the
wall-outline alignment used by verify_map.py.  Both overlays are therefore independent.

    python3 plot_path.py --csv logs/lap_path.csv --name factory_map
"""
from __future__ import annotations

import argparse
import csv
import math
import os

import numpy as np
import yaml

import verify_map

MAP_DIR = '/home/admin/factory_slam/maps'
REQUIRED = ('sim_time', 'x', 'y', 'yaw', 'map_odom_x', 'map_odom_y', 'map_odom_yaw')


def read_path(path):
    rows = []
    with open(path, newline='') as fh:
        reader = csv.DictReader(fh)
        missing = [c for c in REQUIRED if c not in (reader.fieldnames or [])]
        if missing:
            raise SystemExit(f'{path} is missing columns {missing}; '
                             f'record a new trajectory with the current drive_factory.py')
        for row in reader:
            rows.append(tuple(float(row[c]) for c in REQUIRED))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--csv', default='/home/admin/factory_slam/logs/lap_path.csv')
    ap.add_argument('--name', default='factory_map')
    ap.add_argument('--out', default=None)
    ap.add_argument('--scale', type=int, default=6)
    args = ap.parse_args()

    meta = yaml.safe_load(open(os.path.join(MAP_DIR, f'{args.name}.yaml')))
    resolution = float(meta['resolution'])
    origin = [float(meta['origin'][0]), float(meta['origin'][1])]
    pixels, _ = verify_map.read_pgm(os.path.join(MAP_DIR, f'{args.name}.pgm'))
    occ = verify_map.occupancy_from_pgm(pixels)
    center, angle, outer = verify_map.resolve_alignment(occ, resolution, origin)

    samples = read_path(args.csv)
    if len(samples) < 2:
        raise SystemExit(f'{args.csv} has too few samples')

    odom = np.array([[s[1], s[2]] for s in samples])
    yaw = np.array([s[3] for s in samples])
    mo = np.array([[s[4], s[5]] for s in samples])
    mo_yaw = np.array([s[6] for s in samples])
    rotation = np.stack([np.cos(mo_yaw), np.sin(mo_yaw)], axis=1)
    path_map = np.stack([mo[:, 0] + rotation[:, 0] * odom[:, 0] - rotation[:, 1] * odom[:, 1],
                         mo[:, 1] + rotation[:, 1] * odom[:, 0] + rotation[:, 0] * odom[:, 1]], axis=1)

    from PIL import Image, ImageDraw
    rgb = np.full(occ.shape + (3,), 70, dtype=np.uint8)
    rgb[occ == 0] = (255, 255, 255)
    rgb[(occ > 0) & (occ < 50)] = (150, 150, 150)
    rgb[occ >= 50] = (0, 0, 0)
    scale = args.scale
    image = Image.fromarray(np.flipud(rgb), 'RGB').resize(
        (occ.shape[1] * scale, occ.shape[0] * scale), Image.NEAREST)
    draw = ImageDraw.Draw(image)

    def to_px(x, y):
        return ((x - origin[0]) / resolution * scale,
                image.height - (y - origin[1]) / resolution * scale)

    for name, rect in {**verify_map.WALLS, **verify_map.RACKS, **verify_map.OBSTACLE}.items():
        poly = [to_px(*p) for p in verify_map.rotated_rect_corners(rect, center, angle)]
        draw.polygon(poly, outline=(230, 40, 40), width=2)
        draw.text((poly[0][0] + 3, poly[0][1] + 3), name, fill=(230, 40, 40))

    points = [to_px(x, y) for x, y in path_map]
    draw.line(points, fill=(30, 120, 255), width=3)
    for p, colour in ((points[0], (0, 170, 0)), (points[-1], (255, 140, 0))):
        draw.ellipse([p[0] - 8, p[1] - 8, p[0] + 8, p[1] + 8], outline=colour, width=3)

    out = args.out or os.path.join(MAP_DIR, f'{args.name}_path.png')
    image.save(out)

    step = np.hypot(np.diff(odom[:, 0]), np.diff(odom[:, 1])).sum()
    closure = math.hypot(odom[-1, 0] - odom[0, 0], odom[-1, 1] - odom[0, 1])
    print(f'samples          : {len(samples)}')
    print(f'sim time span    : {samples[-1][0] - samples[0][0]:.1f} s')
    print(f'travelled (odom) : {step:.3f} m')
    print(f'start->end (odom): {closure:.3f} m')
    print(f'odom bounds      : x[{odom[:,0].min():.2f}, {odom[:,0].max():.2f}] '
          f'y[{odom[:,1].min():.2f}, {odom[:,1].max():.2f}]')
    print(f'map->odom yaw    : {math.degrees(mo_yaw.min()):.1f} .. {math.degrees(mo_yaw.max()):.1f} deg '
          f'(slam keeps correcting the odom frame)')
    print(f'figure           : {out}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
