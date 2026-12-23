#!/usr/bin/env python3
"""Offline verification of a saved factory map against the handover ground truth.

SLAM is free to choose the orientation of the ``map`` frame: it starts from the robot's odometry
pose, which itself has no absolute heading reference in the sim.  So the check is

    is there a single rigid transform that puts every factory structure (four walls, two racks,
    the kinematic obstacle) where the handover document says it is?

The transform is estimated from the map itself (principal axes and centroid of the free space,
which is the room interior), then the expected footprints are projected into the map frame and
scored.  A correct map needs every structure to carry occupied cells while the known free spots
(the driven lap waypoints) stay free.

    python3 verify_map.py --name factory_map --render
"""
from __future__ import annotations

import argparse
import json
import math
import os

import numpy as np

FACTORY = '/home/admin/factory_slam'
MAP_DIR = os.path.join(FACTORY, 'maps')

# Ground truth in world coordinates (outer bounds, metres) and the room reference.
WALLS = {
    'youqiang': (-2.10, -1.90, -3.00, 3.00),
    'zuoqiang': (7.90, 8.10, -3.00, 3.00),
    'qianqiang': (-2.00, 8.00, -3.10, -2.90),
    'houqiang': (-2.00, 8.00, 2.90, 3.10),
}
RACKS = {
    'huojia1': (1.00, 3.00, 1.25, 1.75),
    'huojia2': (4.00, 6.00, -1.25, -0.75),
}
OBSTACLE = {'moving_obstacle_1': (2.50, 3.50, 0.12, 0.62)}
FREE_SPOTS = {
    'lower_corridor': (0.0, -2.2),
    'lower_right': (7.2, -2.2),
    'upper_right': (7.2, 2.3),
    'upper_corridor': (-1.0, 2.3),
    'left_middle': (-1.0, 0.0),
}
LOOP = [(0.0, -2.2), (7.2, -2.2), (7.2, 2.3), (-1.0, 2.3), (-1.0, 0.0), (0.0, 0.0)]
ROOM_CENTER_WORLD = (3.0, 0.0)


def read_pgm(path):
    with open(path, 'rb') as fh:
        data = fh.read()
    parts = data.split(b'\n', 3)
    assert parts[0].strip() == b'P5', 'only binary P5 PGM is supported'
    width, height = (int(v) for v in parts[1].split())
    maxval = int(parts[2])
    pixels = np.frombuffer(parts[3][:width * height], dtype=np.uint8).reshape(height, width)
    return pixels, maxval


def occupancy_from_pgm(pixels, occupied_thresh=0.65):
    """PGM -> OccupancyGrid-like values (0 free, 100 occupied, -1 unknown), map frame (y up)."""
    occ = np.full(pixels.shape, -1, dtype=np.int16)
    occ[pixels >= 250 - 5] = 0
    occ[pixels <= 0 + 5] = 100
    return np.flipud(occ)


def largest_component(mask):
    """Boolean mask -> boolean mask of its largest 4-connected component (walls form one ring)."""
    visited = np.zeros(mask.shape, dtype=bool)
    best = np.zeros(mask.shape, dtype=bool)
    best_size = 0
    rows, cols = np.nonzero(mask)
    for r0, c0 in zip(rows, cols):
        if visited[r0, c0]:
            continue
        stack = [(r0, c0)]
        visited[r0, c0] = True
        cells = []
        while stack:
            r, c = stack.pop()
            cells.append((r, c))
            for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                rr, cc = r + dr, c + dc
                if 0 <= rr < mask.shape[0] and 0 <= cc < mask.shape[1] \
                        and mask[rr, cc] and not visited[rr, cc]:
                    visited[rr, cc] = True
                    stack.append((rr, cc))
        if len(cells) > best_size:
            best_size = len(cells)
            best = np.zeros(mask.shape, dtype=bool)
            idx = np.array(cells)
            best[idx[:, 0], idx[:, 1]] = True
    return best


def estimate_alignment(occ, resolution, origin):
    """Rigid world -> map transform from the room's wall outline.

    The four walls form the largest connected occupied structure in the map (the racks and the
    obstacle are separate blobs), so its centroid is the room centre and its principal axes are
    the room axes.  Using the walls instead of the free space keeps stray free cells (ground
    returns during chassis tilt) from biasing the estimate.
    """
    walls = largest_component(occ >= 50)
    rows, cols = np.nonzero(walls)
    xs = origin[0] + (cols + 0.5) * resolution
    ys = origin[1] + (rows + 0.5) * resolution
    points = np.stack([xs, ys], axis=1)
    center = points.mean(axis=0)
    cov = np.cov((points - center).T)
    values, vectors = np.linalg.eigh(cov)
    major = vectors[:, int(np.argmax(values))]
    angle = math.atan2(major[1], major[0])
    # the walls are an outline, so the centroid is the room centre and the extents are the
    # outer room size; report them for the sanity check.
    c, s = math.cos(angle), math.sin(angle)
    u = (points[:, 0] - center[0]) * c + (points[:, 1] - center[1]) * s
    v = -(points[:, 0] - center[0]) * s + (points[:, 1] - center[1]) * c
    outer = (float(u.max() - u.min()), float(v.max() - v.min()))
    return center, angle, outer


def resolve_alignment(occ, resolution, origin):
    """estimate_alignment() plus the sign choice of the principal axis.

    A principal axis has no direction, so the +180 deg branch is scored against the expected
    factory structures and the better one is returned.
    """
    center, angle, outer = estimate_alignment(occ, resolution, origin)
    scored = [(score_alignment(occ, resolution, origin, candidate, center), candidate)
              for candidate in (angle, angle + math.pi)]
    return center, max(scored, key=lambda item: item[0])[1], outer


def transform_world_to_map(points, center_map, angle):
    c, s = math.cos(angle), math.sin(angle)
    rotation = np.array([[c, -s], [s, c]])
    shifted = np.asarray(points, dtype=float) - np.array(ROOM_CENTER_WORLD)
    return shifted @ rotation.T + center_map


def count_in_rect(occ, resolution, origin, rect, pad=0.15, want_occupied=True):
    x0, x1, y0, y1 = rect
    c0 = int((x0 - pad - origin[0]) / resolution)
    c1 = int(np.ceil((x1 + pad - origin[0]) / resolution))
    r0 = int((y0 - pad - origin[1]) / resolution)
    r1 = int(np.ceil((y1 + pad - origin[1]) / resolution))
    c0, c1 = max(c0, 0), min(c1, occ.shape[1])
    r0, r1 = max(r0, 0), min(r1, occ.shape[0])
    if c1 <= c0 or r1 <= r0:
        return 0, 0
    block = occ[r0:r1, c0:c1]
    total = int(block.size)
    if want_occupied:
        return int((block >= 50).sum()), total
    return int((block == 0).sum()), total


def rotated_rect_corners(rect, center_map, angle):
    x0, x1, y0, y1 = rect
    corners = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=float)
    return transform_world_to_map(corners, center_map, angle)


def score_alignment(occ, resolution, origin, angle, center_map, pad=0.15):
    structures = {**WALLS, **RACKS, **OBSTACLE}
    total = 0
    for rect in structures.values():
        corners = rotated_rect_corners(rect, center_map, angle)
        # axis-aligned bounds of the rotated rectangle: good enough for a hit count
        lo, hi = corners.min(axis=0), corners.max(axis=0)
        hits, _ = count_in_rect(occ, resolution, origin, (lo[0], hi[0], lo[1], hi[1]), pad=0)
        total += hits
    return total


def render(occ, resolution, origin, center_map, angle, path, drive=None):
    from PIL import Image, ImageDraw
    scale = 6
    rgb = np.full(occ.shape + (3,), 70, dtype=np.uint8)
    rgb[occ == 0] = (255, 255, 255)
    rgb[(occ > 0) & (occ < 50)] = (150, 150, 150)
    rgb[occ >= 50] = (0, 0, 0)
    image = Image.fromarray(np.flipud(rgb), 'RGB').resize(
        (occ.shape[1] * scale, occ.shape[0] * scale), Image.NEAREST)
    draw = ImageDraw.Draw(image)

    def to_px(p):
        x, y = p
        return ((x - origin[0]) / resolution * scale, image.height - (y - origin[1]) / resolution * scale)

    for name, rect in {**WALLS, **RACKS, **OBSTACLE}.items():
        poly = [to_px(p) for p in rotated_rect_corners(rect, center_map, angle)]
        draw.polygon(poly, outline=(230, 40, 40), width=2)
        draw.text((poly[0][0] + 3, poly[0][1] + 3), name, fill=(230, 40, 40))
    path_px = [to_px(p) for p in transform_world_to_map(LOOP, center_map, angle)]
    draw.line(path_px, fill=(30, 120, 255), width=2)
    for p in path_px:
        draw.ellipse([p[0] - 4, p[1] - 4, p[0] + 4, p[1] + 4], outline=(30, 120, 255), width=2)
    image.save(path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--name', default='factory_map')
    ap.add_argument('--render', action='store_true')
    ap.add_argument('--output', default=None)
    args = ap.parse_args()

    pgm = os.path.join(MAP_DIR, f'{args.name}.pgm')
    yaml_path = os.path.join(MAP_DIR, f'{args.name}.yaml')
    import yaml
    meta = yaml.safe_load(open(yaml_path))
    resolution = float(meta['resolution'])
    origin = [float(meta['origin'][0]), float(meta['origin'][1])]
    pixels, _ = read_pgm(pgm)
    occ = occupancy_from_pgm(pixels)

    center_map, angle, outer_size = resolve_alignment(occ, resolution, origin)

    structures = {**WALLS, **RACKS, **OBSTACLE}
    result = {
        'map': pgm,
        'resolution': resolution,
        'origin': origin,
        'grid': [int(occ.shape[1]), int(occ.shape[0])],
        'wall_outline_size_m': [round(outer_size[0], 3), round(outer_size[1], 3)],
        'occupied_cells': int((occ >= 50).sum()),
        'free_cells': int((occ == 0).sum()),
        'alignment': {
            'room_center_in_map': [round(float(v), 3) for v in center_map],
            'world_x_axis_angle_deg': round(math.degrees(angle) % 180.0, 3),
            'note': 'world -> map = rotate by this angle about the room centre',
        },
        'structures': {},
        'free_spots': {},
    }
    failures = []
    for name, rect in structures.items():
        corners = rotated_rect_corners(rect, center_map, angle)
        lo, hi = corners.min(axis=0), corners.max(axis=0)
        hits, total = count_in_rect(occ, resolution, origin, (lo[0], hi[0], lo[1], hi[1]), pad=0.0)
        result['structures'][name] = {'occupied_cells': hits, 'cells_considered': total}
        if hits < 5:
            failures.append(f'{name}: only {hits} occupied cells where the {name} should be')
    for name, xy in FREE_SPOTS.items():
        point = transform_world_to_map([xy], center_map, angle)[0]
        hits, total = count_in_rect(occ, resolution, origin,
                                    (point[0] - 0.25, point[0] + 0.25, point[1] - 0.25, point[1] + 0.25),
                                    pad=0.0, want_occupied=False)
        result['free_spots'][name] = {'map_xy': [round(float(v), 3) for v in point], 'free_cells': hits}
        if hits < 4:
            failures.append(f'{name}: {hits} free cells at a spot the robot drove through')

    # room size sanity check: the outer wall ring must measure close to 10.2 x 6.2 m
    lo_ok = 9.2 <= outer_size[0] <= 11.4 and 5.2 <= outer_size[1] <= 7.4
    if not lo_ok:
        failures.append(f'wall outline measures {outer_size[0]:.2f} x {outer_size[1]:.2f} m, '
                        f'expected about 10.2 x 6.2 m')
    result['wall_outline_within_tolerance'] = lo_ok

    if args.render:
        png = os.path.join(MAP_DIR, f'{args.name}_verified.png')
        render(occ, resolution, origin, center_map, angle, png,
               drive=json.load(open(os.path.join(FACTORY, 'logs', 'accept_factory_move.json')))
               if os.path.exists(os.path.join(FACTORY, 'logs', 'accept_factory_move.json')) else None)
        result['verified_png'] = png

    result['passed'] = not failures
    result['failures'] = failures
    out = args.output or os.path.join(MAP_DIR, f'{args.name}_verify.json')
    with open(out, 'w') as fh:
        json.dump(result, fh, indent=2)
    print(json.dumps(result, indent=2))
    if failures:
        print('FAIL:', *failures, sep='\n  ', flush=True)
        return 1
    print('PASS: saved map matches the handover factory layout.', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
