#!/usr/bin/env python3
"""Print a saved ROS map (PGM + YAML) as ASCII, with no project-specific logic.

Reads the standard map_saver PGM (0 = occupied, 254 = free, 205 = unknown) and prints it in the
map's own coordinates, so the factory layout can be eyeballed in a terminal or piped to a file.

    python3 ascii_map.py --name factory_map --cell 0.25
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import yaml

MAP_DIR = '/home/admin/factory_slam/maps'


def read_pgm(path):
    with open(path, 'rb') as fh:
        data = fh.read()
    magic, dims, maxval, rest = data.split(b'\n', 3)
    assert magic.strip() == b'P5'
    width, height = (int(v) for v in dims.split())
    return np.frombuffer(rest[:width * height], dtype=np.uint8).reshape(height, width), width, height


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--name', default='factory_map')
    ap.add_argument('--cell', type=float, default=0.25, help='ASCII cell size in metres')
    args = ap.parse_args()

    meta = yaml.safe_load(open(os.path.join(MAP_DIR, f'{args.name}.yaml')))
    resolution = float(meta['resolution'])
    ox, oy = float(meta['origin'][0]), float(meta['origin'][1])
    pixels, width, height = read_pgm(os.path.join(MAP_DIR, f'{args.name}.pgm'))
    # PGM row 0 is the top = highest y, so flip to get a y-up grid
    grid = np.flipud(pixels)

    step = max(1, int(round(args.cell / resolution)))
    print(f'{args.name}: {width}x{height} cells @ {resolution} m, origin ({ox:.3f}, {oy:.3f})')
    print(f'1 char = {step * resolution:.2f} m; "#" occupied, "." free, " " unknown')
    for r in range(height - 1, -1, -step):
        row = ''
        for c in range(0, width, step):
            block = grid[max(r - step + 1, 0):r + 1, c:c + step]
            occupied = float((block <= 5).mean())
            free = float((block >= 250).mean())
            row += '#' if occupied >= 0.20 else ('.' if free >= 0.50 else ' ')
        y = oy + r * resolution
        print(f'{y:6.2f} {row}')
    print('        ' + ''.join('|' if abs(ox + c * resolution - round(ox + c * resolution)) < resolution
                               else ' ' for c in range(0, width, step)))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
