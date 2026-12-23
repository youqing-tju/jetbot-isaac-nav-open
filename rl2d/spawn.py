# -*- coding: utf-8 -*-
"""Episode sampling, obstacle variants and A* global paths for the 2D factory.

Everything here works in the MAP frame except at the boundaries:
  * obstacle variants are generated as world-frame boxes (so the exact same numbers
    can be baked into Isaac USD scenes by eval/bake_variants.py);
  * sample_episode() returns map-frame start/goal; world conversion happens at the
    call site through atomlib.frames.

Determinism contract: obstacle_boxes_for_seed(seed, fmap) must be a pure function of
(seed, map) -- training, USD baking and evaluation all call it with the same seed.
"""
import heapq
import math

import numpy as np

from atomlib import frames
from atomlib.constants import ROBOT_RADIUS

# Candidate box sizes (sx, sy) in metres, world axis-aligned.  Kept modest so the
# factory corridors stay passable.
BOX_SIZES = [(0.6, 0.6), (0.8, 0.5), (1.0, 0.5), (0.5, 0.8)]
# Probe pairs (world frame) used to prove a spawned obstacle set keeps the factory
# connected: roughly the SLAM acceptance lap plus one shelf-gap crossing.
CONNECTIVITY_PROBES_WORLD = [
    ((0.0, -2.2), (7.2, -2.2)),
    ((7.2, -2.2), (7.2, 2.3)),
    ((7.2, 2.3), (-1.0, 2.3)),
    ((-1.0, 2.3), (0.0, -2.2)),
    ((-1.0, 0.0), (7.2, -0.3)),
]


# --------------------------------------------------------------------------- A*
def astar(occ_blocked, start_cell, goal_cell):
    """8-connected A* on a boolean grid (True = blocked).

    start/goal cells are (col, row).  Returns the cell path [(c, r), ...] or None.
    """
    rows, cols = occ_blocked.shape
    sx, sy = int(start_cell[0]), int(start_cell[1])
    gx, gy = int(goal_cell[0]), int(goal_cell[1])
    for cx, cy in ((sx, sy), (gx, gy)):
        if not (0 <= cx < cols and 0 <= cy < rows) or occ_blocked[cy, cx]:
            return None
    openh = [(0.0, sx, sy)]
    came = {}
    gscore = {(sx, sy): 0.0}
    closed = set()
    while openh:
        _, cx, cy = heapq.heappop(openh)
        if (cx, cy) in closed:
            continue
        closed.add((cx, cy))
        if (cx, cy) == (gx, gy):
            path = [(cx, cy)]
            while (cx, cy) in came:
                cx, cy = came[(cx, cy)]
                path.append((cx, cy))
            return path[::-1]
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                if dx == 0 and dy == 0:
                    continue
                nx, ny = cx + dx, cy + dy
                if not (0 <= nx < cols and 0 <= ny < rows) or occ_blocked[ny, nx]:
                    continue
                if dx and dy and (occ_blocked[cy, nx] or occ_blocked[ny, cx]):
                    continue  # no corner cutting through blocked cells
                ng = gscore[(cx, cy)] + (math.sqrt(2.0) if dx and dy else 1.0)
                if ng < gscore.get((nx, ny), math.inf):
                    gscore[(nx, ny)] = ng
                    came[(nx, ny)] = (cx, cy)
                    h = math.hypot(gx - nx, gy - ny)
                    heapq.heappush(openh, (ng + h, nx, ny))
    return None


def los_free(occ_blocked, c0, r0, c1, r1):
    """Supercover line-of-sight between two cells on a boolean grid."""
    dc, dr = abs(c1 - c0), abs(r1 - r0)
    n = max(dc, dr) + 1
    for i in range(n):
        t = i / max(n - 1, 1)
        c = int(round(c0 + (c1 - c0) * t))
        r = int(round(r0 + (r1 - r0) * t))
        if occ_blocked[r, c]:
            return False
    return True


def smooth_path(occ_blocked, path_cells):
    """Greedy line-of-sight shortcutting of an A* cell path."""
    if not path_cells or len(path_cells) < 3:
        return path_cells
    out = [path_cells[0]]
    i = 0
    while i < len(path_cells) - 1:
        j = len(path_cells) - 1
        while j > i + 1 and not los_free(occ_blocked, *path_cells[i], *path_cells[j]):
            j -= 1
        out.append(path_cells[j])
        i = j
    return out


def global_path(fmap, start_map, goal_map, radius=ROBOT_RADIUS + 0.05):
    """A* + smoothing between two map-frame points.

    Returns (path_xy Nx2 ndarray in map metres, inflated_grid) or (None, inflated).
    The robot is treated as a disc of `radius` (robot radius + safety margin).
    """
    blocked = fmap.grid.inflated(radius)
    sc = fmap.grid.world_to_cell(*start_map)
    gc = fmap.grid.world_to_cell(*goal_map)
    cells = astar(blocked, sc, gc)
    if cells is None:
        return None, blocked
    cells = smooth_path(blocked, cells)
    pts = np.array([fmap.grid.cell_to_world(c, r) for c, r in cells], dtype=np.float64)
    pts[0] = start_map
    pts[-1] = goal_map
    return pts, blocked


# ----------------------------------------------------------------- obstacle boxes
def obstacle_boxes_for_seed(seed, fmap, count=2):
    """Deterministically spawn `count` extra boxes for eval/training variants.

    Returns a list of (cx, cy, sx, sy) in WORLD metres.  Boxes are rejected when
    they touch existing structure, sit too close to the default robot spawn, or
    disconnect any of the CONNECTIVITY_PROBES_WORLD pairs (A* on the inflated map).
    """
    rng = np.random.default_rng(seed)
    boxes = []
    for _attempt in range(200):
        if len(boxes) >= count:
            break
        sx, sy = BOX_SIZES[rng.integers(len(BOX_SIZES))]
        # sample in world frame inside the room, away from walls
        cx = rng.uniform(-1.0, 7.0)
        cy = rng.uniform(-2.2, 2.2)
        if math.hypot(cx, cy) < 1.2:
            continue  # keep the robot spawn region clear
        box = (cx, cy, float(sx), float(sy))
        mx, my, _ = frames.world_to_map(cx, cy)
        # box must not overlap existing structure: its swept disc must have been free
        if not fmap.grid.is_free(mx, my, max(sx, sy) * 0.75):
            continue
        if any(abs(cx - px) < (sx + psx) * 0.5 + 0.3 and abs(cy - py) < (sy + psy) * 0.5 + 0.3
               for px, py, psx, psy in boxes):
            continue  # keep boxes separate
        variant = fmap.with_boxes(boxes + [box])
        ok = True
        for a_w, b_w in CONNECTIVITY_PROBES_WORLD:
            a_m = frames.world_to_map(*a_w)[:2]
            b_m = frames.world_to_map(*b_w)[:2]
            path, _ = global_path(variant, a_m, b_m)
            if path is None:
                ok = False
                break
        if ok:
            boxes.append(box)
    if len(boxes) < count:
        raise RuntimeError(f'seed {seed}: could only place {len(boxes)}/{count} boxes')
    return boxes


# -------------------------------------------------------------------- episodes
def random_free_map_point(rng, fmap, radius=ROBOT_RADIUS + 0.1):
    """Uniform-ish random free map-frame point."""
    occ = fmap.occ
    rows, cols = np.nonzero(~occ)
    for _ in range(1000):
        i = rng.integers(len(rows))
        x, y = fmap.grid.cell_to_world(cols[i], rows[i])
        if fmap.grid.is_free(x, y, radius):
            return x, y
    raise RuntimeError('could not sample a free point')


def sample_episode(rng, fmap, min_dist=3.0, max_dist=99.0, radius=ROBOT_RADIUS + 0.1):
    """Random (start_map, goal_map) pair, euclidean distance >= min_dist, with a
    proven inflated-A* connection.  Positions are map-frame (x, y)."""
    for _ in range(200):
        a = random_free_map_point(rng, fmap, radius)
        b = random_free_map_point(rng, fmap, radius)
        if math.hypot(a[0] - b[0], a[1] - b[1]) < min_dist:
            continue
        if math.hypot(a[0] - b[0], a[1] - b[1]) > max_dist:
            continue
        path, _ = global_path(fmap, a, b)
        if path is not None:
            return a, b
    raise RuntimeError('could not sample a solvable episode')


def sample_episode_crossing(rng, fmap, cross_world_x, min_dist=3.0,
                            radius=ROBOT_RADIUS + 0.1, tries=400):
    """Episode whose start and goal lie on OPPOSITE sides of a world-x corridor.

    Added 2026-10-11 (dynamic-obstacle curriculum): the shuttle sweeps the whole
    corridor in 3.0 s while the robot needs ~3.3 s to cross, so a non-avoiding
    policy is guaranteed to collide.  Uniform episode sampling almost never puts
    the corridor on the path (min_dist 3.0 keeps episodes short), so the avoidance
    signal was too sparse for the hybrid policy.  Biasing a fraction of episodes
    to cross the shuttle lane forces the policy to learn gap-timing/avoidance.

    Returns (start_map, goal_map) or None if sampling failed.
    """
    x_lo, x_hi = cross_world_x
    for _ in range(tries):
        a = random_free_map_point(rng, fmap, radius)
        b = random_free_map_point(rng, fmap, radius)
        awx = frames.map_to_world(a[0], a[1])[0]
        bwx = frames.map_to_world(b[0], b[1])[0]
        if not ((awx < x_lo and bwx > x_hi) or (bwx < x_lo and awx > x_hi)):
            continue
        if math.hypot(a[0] - b[0], a[1] - b[1]) < min_dist:
            continue
        path, _ = global_path(fmap, a, b)
        if path is not None:
            return a, b
    return None


def world_pair(start_map, goal_map):
    """Helper: map-frame pair -> world-frame pair (for logging/episode files)."""
    return frames.map_to_world(*start_map)[:2], frames.map_to_world(*goal_map)[:2]
