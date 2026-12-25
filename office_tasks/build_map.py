"""Rebuild this Office v1 map from its exported root layer and scene configuration."""
import argparse
import json
import re
from pathlib import Path

import numpy as np


def build(layout, config, output):
    scene = layout.read_text()
    room = json.loads(config.read_text())["room"]
    x_min, x_max = room["interior_x"]
    y_min, y_max = room["interior_y"]
    resolution = 0.05
    origin = (-4.35, -19.05)
    rows, cols = 422, 220
    y, x = np.mgrid[:rows, :cols]
    x = origin[0] + (x + 0.5) * resolution
    y = origin[1] + (y + 0.5) * resolution
    occupied = (x < x_min) | (x > x_max) | (y < y_min) | (y > y_max)
    boxes = re.findall(r'def Cube "(box_\d{4}|wall_[xy][01]|box_gap2)"[^{}]*\{([^{}]+)\}', scene)
    if len(boxes) != 86:
        raise ValueError("Office v1 expects 81 furniture boxes, 4 outer wall segments and 1 carton; check scene version.")
    half_cell = resolution / 2
    for _, block in boxes:
        def vector(name):
            match = re.search(r'xformOp:' + name + r' = \(([^)]+)\)', block)
            return tuple(map(float, match[1].split(',')))
        cx, cy, _ = vector('translate')
        hx, hy, _ = vector('scale')
        occupied |= (abs(x-cx) <= hx+half_cell) & (abs(y-cy) <= hy+half_cell)
    obstacles = json.loads(config.read_text())['static_obstacles']
    bin_object = next(o for o in obstacles if o['name'] == 'bin_gap3')
    bx, by = bin_object['xy']
    occupied |= np.hypot(np.maximum(abs(x-bx)-half_cell, 0),
                         np.maximum(abs(y-by)-half_cell, 0)) <= bin_object['size'][0]/2
    pixels = np.flipud(np.where(occupied, 0, 254)).astype('uint8')
    output.mkdir(parents=True, exist_ok=True)
    (output/'office.pgm').write_bytes(f'P5\n{cols} {rows}\n255\n'.encode()+pixels.tobytes())
    (output/'office.yaml').write_text('image: office.pgm\nresolution: 0.05\norigin: [-4.35, -19.05, 0.0]\nnegate: 0\noccupied_thresh: 0.65\nfree_thresh: 0.196\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ['layout', 'config', 'output']:
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    build(args.layout, args.config, args.output)
