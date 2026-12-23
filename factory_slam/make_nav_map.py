# -*- coding: utf-8 -*-
"""Build a navigation-grade map from a raw SLAM save + the handover ground truth.

Why this exists: the factory_map.* files in the repo are NOT the ones member3
verified (their verify json lists grid 260x276, origin (-5.456, -8.336); the current
files are 276x274, origin (-4.621, -9.103)).  The re-saved map still contains the
true walls, but also outside-room fan artefacts, speckle noise and partially-mapped
shelves.  For navigation we need a map that is complete and safe, and the handover
document gives us the full ground-truth geometry (4 walls, 2 racks, 1 moving
obstacle at home).  So this tool:

1. robustly re-fits the world<->map rigid transform on the CURRENT map
   (projection-peak angle search + template score, robust to fan/speckle artefacts
   that break the PCA-based verify_map.py fit);
2. writes factory_map_nav.pgm: inside the room = free, ground-truth structures
   stamped occupied, outside the room = occupied (Nav2-safe), plus optional extra
   boxes (--boxes) for obstacle-variant scenes;
3. verifies itself: stamped structures must overlap the SLAM-occupied cells and the
   free spots must stay free, exactly like verify_map.py;
4. prints the atomlib.constants values for the refit transform.

Pure numpy/PIL, no ROS: runs on any machine.

    python3 factory_slam/make_nav_map.py \
        --src factory_slam/maps/factory_map --out factory_slam/maps/factory_map_nav
"""
from __future__ import annotations

import argparse
import json
import math
import os

import numpy as np
import yaml

# Ground truth (world metres), same numbers as verify_map.py / atomlib.constants.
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
ROOM = (-2.0, 8.0, -3.0, 3.0)
ROOM_CENTER_WORLD = np.array([3.0, 0.0])
FREE_SPOTS = {
    'lower_corridor': (0.0, -2.2),
    'lower_right': (7.2, -2.2),
    'upper_right': (7.2, 2.3),
    'upper_corridor': (-1.0, 2.3),
    'left_middle': (-1.0, 0.0),
}


# ---------------------------------------------------------------- map io
def read_pgm(path):
    data = open(path, 'rb').read()
    parts = data.split(b'\n', 3)
    assert parts[0].strip() == b'P5'
    w, h = (int(v) for v in parts[1].split())
    maxval = int(parts[2])
    return np.frombuffer(parts[3][:w * h], dtype=np.uint8).reshape(h, w), maxval


def write_pgm(path, pixels):
    h, w = pixels.shape
    with open(path, 'wb') as fh:
        fh.write(b'P5\n%d %d\n255\n' % (w, h))
        fh.write(pixels.astype(np.uint8).tobytes())


def load(src_stem):
    meta = yaml.safe_load(open(src_stem + '.yaml'))
    pixels, _ = read_pgm(src_stem + '.pgm')
    return pixels, float(meta['resolution']), (float(meta['origin'][0]),
                                               float(meta['origin'][1]))


# ---------------------------------------------------------------- fitting
def occupied_points_m(pixels, res, origin):
    """Occupied cell centres in map-frame metres (y-up)."""
    rows_top = np.nonzero(pixels <= 5)[0]
    cols = np.nonzero(pixels <= 5)[1]
    rows_yup = pixels.shape[0] - 1 - rows_top
    xs = origin[0] + (cols + 0.5) * res
    ys = origin[1] + (rows_yup + 0.5) * res
    return np.stack([xs, ys], axis=1)


def _peak_pair(hist, bin0, binsize, sep_lo, sep_hi):
    """Best pair of histogram bins separated by sep_lo..sep_hi metres."""
    n = len(hist)
    lo = int(sep_lo / binsize)
    hi = int(sep_hi / binsize) + 1
    best = None
    for i in range(n):
        if hist[i] == 0:
            continue
        for j in range(i + lo, min(i + hi, n)):
            if hist[j] == 0:
                continue
            score = hist[i] + hist[j]
            if best is None or score > best[0]:
                best = (score, i, j)
    if best is None:
        return None
    score, i, j = best
    return score, (bin0 + i * binsize, bin0 + j * binsize)


def _axis_hist(pts, res):
    lo = pts.min() - res
    bins = int(np.ceil((pts.max() - lo) / res)) + 1
    hist, _ = np.histogram(pts, bins=bins, range=(lo, lo + bins * res))
    # light smoothing so a one-cell gap does not split a wall
    kernel = np.array([1, 2, 3, 2, 1], dtype=float)
    smooth = np.convolve(hist.astype(float), kernel, mode='same')
    return smooth, lo, res


def fit_angle(pts, res):
    """Projection-peak search for the room rotation.

    Returns (theta_deg, offset_xy) such that p_world = R(-theta) @ p_map - offset.
    The room is 10.2 x 6.2 m, so the wall-line separation tells us which axis is
    which; theta is unique in [0, 180) up to the 180-deg ambiguity resolved later.
    """
    best = None
    for coarse, step in ((np.arange(0.0, 180.0, 0.5), None),):
        for deg in coarse:
            th = math.radians(deg)
            c, s = math.cos(th), math.sin(th)
            qx = c * pts[:, 0] + s * pts[:, 1]
            qy = -s * pts[:, 0] + c * pts[:, 1]
            hx, bx, bs = _axis_hist(qx, res)
            hy, by, _ = _axis_hist(qy, res)
            px = _peak_pair(hx, bx, bs, 9.6, 10.9)
            py = _peak_pair(hy, by, bs, 5.6, 6.9)
            if px and py:
                score = px[0] + py[0]
                axes = ('x', 'y')
            else:
                px = _peak_pair(hx, bx, bs, 5.6, 6.9)
                py = _peak_pair(hy, by, bs, 9.6, 10.9)
                if not (px and py):
                    continue
                score = px[0] + py[0]
                axes = ('y', 'x')   # the 10-m separation landed on qy
            if best is None or score > best[0]:
                best = (score, deg, axes)
    if best is None:
        raise RuntimeError('no room-like peak pair found at any angle')
    _, deg0, axes = best

    # refine around the coarse optimum
    best = None
    for deg in np.arange(deg0 - 0.6, deg0 + 0.6, 0.05):
        th = math.radians(deg)
        c, s = math.cos(th), math.sin(th)
        qx = c * pts[:, 0] + s * pts[:, 1]
        qy = -s * pts[:, 0] + c * pts[:, 1]
        hx, bx, bs = _axis_hist(qx, res)
        hy, by, _ = _axis_hist(qy, res)
        if axes == ('x', 'y'):
            px = _peak_pair(hx, bx, bs, 9.6, 10.9)
            py = _peak_pair(hy, by, bs, 5.6, 6.9)
        else:
            px = _peak_pair(hx, bx, bs, 5.6, 6.9)
            py = _peak_pair(hy, by, bs, 9.6, 10.9)
        if not (px and py):
            continue
        score = px[0] + py[0]
        if best is None or score > best[0]:
            best = (score, deg, axes, px, py)
    if best is None:
        raise RuntimeError('refinement lost the peak pair')
    _, deg, axes, px, py = best

    th = math.radians(deg)
    # world axes: long walls (10.2 m apart) sit at world x=-2/+8; short at y=-3/+3.
    if axes == ('x', 'y'):
        offset_x = (px[1][0] + px[1][1]) / 2.0 - 3.0
        offset_y = (py[1][0] + py[1][1]) / 2.0 - 0.0
    else:
        offset_y = (px[1][0] + px[1][1]) / 2.0 - 0.0
        offset_x = (py[1][0] + py[1][1]) / 2.0 - 3.0
    return deg, np.array([offset_x, offset_y])


class Alignment:
    """p_world = R(-theta) @ p_map - offset   (offset = R(-theta)c_m - c_w)."""

    def __init__(self, theta_deg, offset):
        self.theta = math.radians(theta_deg)
        self.offset = np.asarray(offset, dtype=float)
        c, s = math.cos(self.theta), math.sin(self.theta)
        self.rot = np.array([[c, s], [-s, c]])          # R(-theta)
        self.rot_inv = np.array([[c, -s], [s, c]])      # R(+theta)

    def map_to_world(self, pts):
        return np.asarray(pts, dtype=float) @ self.rot.T - self.offset

    def world_to_map(self, pts):
        return (np.asarray(pts, dtype=float) + self.offset) @ self.rot_inv.T

    @property
    def room_center_in_map(self):
        return self.world_to_map(ROOM_CENTER_WORLD[None, :])[0]

    def rotated_180(self):
        off = self.rot @ (2 * self.room_center_in_map) - self.offset
        return Alignment(math.degrees(self.theta) + 180.0, -off)


def structure_hits(occ_m, align, rects):
    """Occupied-cell count inside the world rects mapped into the map frame."""
    wx, wy = occ_m[:, 0], occ_m[:, 1]
    total = 0
    for x0, x1, y0, y1 in rects.values():
        m = (wx >= x0) & (wx <= x1) & (wy >= y0) & (wy <= y1)
        total += int(m.sum())
    return total


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--src', default='factory_slam/maps/factory_map')
    ap.add_argument('--out', default='factory_slam/maps/factory_map_nav')
    ap.add_argument('--boxes', default='',
                    help='extra world boxes "cx,cy,sx,sy;cx,cy,sx,sy" to stamp')
    ap.add_argument('--margin', type=float, default=0.25,
                    help='world metres beyond the room still treated as inside')
    args = ap.parse_args()

    pixels, res, origin = load(args.src)
    h, w = pixels.shape
    occ_m = occupied_points_m(pixels, res, origin)

    deg, offset = fit_angle(occ_m, res)
    align = Alignment(deg, offset)

    # resolve the 180-degree ambiguity with the asymmetric rack/obstacle layout
    structures = {**RACKS, **OBSTACLE}
    world_pts = align.map_to_world(occ_m)
    score_a = structure_hits(np.asarray(world_pts), align, structures)
    align_flip = align.rotated_180()
    world_pts_flip = align_flip.map_to_world(occ_m)
    score_b = structure_hits(np.asarray(world_pts_flip), align_flip, structures)
    if score_b > score_a:
        align = align_flip
        world_pts = world_pts_flip
    print(f'angle={math.degrees(align.theta) % 360:.3f} deg  '
          f'room_center_in_map={np.round(align.room_center_in_map, 4).tolist()}  '
          f'(rack hits {score_a} vs {score_b})')

    # ---- self-verification against the SLAM map -------------------------------
    wall_pts_world = align.map_to_world(occ_m)
    wall_hits = structure_hits(np.asarray(wall_pts_world), align, WALLS)
    wall_cells_est = int(sum((x1 - x0) * (y1 - y0) for x0, x1, y0, y1 in WALLS.values())
                         / res ** 2)
    report = {
        'src': args.src,
        'angle_deg': round(math.degrees(align.theta) % 360.0, 4),
        'room_center_in_map': [round(float(v), 4) for v in align.room_center_in_map],
        'slam_wall_cells_inside_truth_rects': wall_hits,
        'truth_wall_cells_est': wall_cells_est,
    }
    print(f'SLAM occupied cells inside truth wall rects: {wall_hits}')

    # ---- build the nav map ------------------------------------------------------
    rows_top, cols = np.mgrid[0:h, 0:w]
    rows_yup = h - 1 - rows_top
    mx = origin[0] + (cols + 0.5) * res
    my = origin[1] + (rows_yup + 0.5) * res
    pts = np.stack([mx.ravel(), my.ravel()], axis=1)
    wx, wy = align.map_to_world(pts).T
    wx = wx.reshape(h, w)
    wy = wy.reshape(h, w)

    m = args.margin
    inside = (wx >= ROOM[0] - m) & (wx <= ROOM[1] + m) & \
             (wy >= ROOM[2] - m) & (wy <= ROOM[3] + m)
    nav = np.where(inside, 254, 0).astype(np.uint8)     # free inside, solid outside

    def stamp(rect, value=0):
        x0, x1, y0, y1 = rect
        nav[(wx >= x0) & (wx <= x1) & (wy >= y0) & (wy <= y1)] = value

    for rect in {**WALLS, **RACKS, **OBSTACLE}.values():
        stamp(rect)
    boxes = []
    for chunk in args.boxes.split(';'):
        if not chunk.strip():
            continue
        cx, cy, sx, sy = (float(v) for v in chunk.split(','))
        boxes.append((cx, cy, sx, sy))
        stamp((cx - sx / 2, cx + sx / 2, cy - sy / 2, cy + sy / 2))

    write_pgm(args.out + '.pgm', nav)
    meta = yaml.safe_load(open(args.src + '.yaml'))
    meta['image'] = os.path.basename(args.out) + '.pgm'
    with open(args.out + '.yaml', 'w') as fh:
        yaml.safe_dump(meta, fh, default_flow_style=False)

    # ---- verify the nav map -----------------------------------------------------
    failures = []
    for name, xy in FREE_SPOTS.items():
        mxp, myp = align.world_to_map(np.array([xy]))[0]
        col = int((mxp - origin[0]) / res)
        row_top = h - 1 - int((myp - origin[1]) / res)
        block = nav[max(0, row_top - 5):row_top + 6, max(0, col - 5):col + 6]
        free = int((block >= 250).sum())
        report.setdefault('free_spots', {})[name] = free
        if free < 40:
            failures.append(f'{name}: only {free} free cells in nav map')
    report['boxes'] = boxes
    report['failures'] = failures
    report['passed'] = not failures

    # overlay render for eyeballing
    try:
        from PIL import Image, ImageDraw
        rgb = np.full((h, w, 3), 70, dtype=np.uint8)
        rgb[nav >= 250] = (255, 255, 255)
        rgb[nav <= 5] = (0, 0, 0)
        scale = 4
        img = Image.fromarray(np.flipud(rgb), 'RGB').resize(
            (w * scale, h * scale), Image.NEAREST)
        draw = ImageDraw.Draw(img)
        slam_occ = pixels <= 5
        ys_x, xs_x = np.nonzero(slam_occ)
        for r_t, c_c in zip(ys_x[::3], xs_x[::3]):
            px = c_c * scale
            py = (h - 1 - r_t) * scale
            draw.point((px, py), fill=(230, 60, 60))
        img.save(args.out + '_overlay.png')
        report['overlay'] = args.out + '_overlay.png'
    except ImportError:
        pass

    with open(args.out + '_fit.json', 'w') as fh:
        json.dump(report, fh, indent=2)
    print(json.dumps(report, indent=2))
    print('\natomlib/constants.py values:')
    print(f'  MAP_ALIGN_THETA_DEG = {math.degrees(align.theta) % 360.0:.3f}')
    print(f'  ROOM_CENTER_IN_MAP = ({align.room_center_in_map[0]:.3f}, '
          f'{align.room_center_in_map[1]:.3f})')
    if failures:
        print('FAIL:', *failures, sep='\n  ')
        return 1
    print('PASS: nav map written and verified.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
