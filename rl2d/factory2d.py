# -*- coding: utf-8 -*-
"""2D mirror of the factory for fast PPO training.

Loads the verified SLAM map through atomlib.mapio and provides:
  * vectorised 360-beam ray-casting that mimics the /scan spec (10 Hz, [0.05, 12] m,
    beams counter-clockwise starting at angle_min = -pi, like pointcloud_to_laserscan);
  * disc collision queries;
  * rasterisation of extra world-frame axis-aligned boxes (the eval obstacle variants),
    converted into the map frame through atomlib.frames so training and the Isaac-side
    baked variant scenes see exactly the same geometry.
"""
import numpy as np

from atomlib import frames
from atomlib.constants import ROBOT_RADIUS, SCAN_BEAMS, SCAN_MAX, SCAN_MIN
from atomlib.mapio import GridMap, load_map

# beam layout: match the real /scan message (angle_min=-pi, 360 slots, CCW)
BEAM_OFFSETS = -np.pi + np.arange(SCAN_BEAMS) * (2.0 * np.pi / SCAN_BEAMS)


class FactoryMap:
    """GridMap plus ray-casting and world-frame box rasterisation."""

    def __init__(self, grid: GridMap):
        self.grid = grid

    @classmethod
    def from_yaml(cls, yaml_path, unknown_is_occupied=True):
        return cls(load_map(yaml_path, unknown_is_occupied=unknown_is_occupied))

    # ---- geometry --------------------------------------------------------------
    @property
    def occ(self):
        return self.grid.occ

    @property
    def resolution(self):
        return self.grid.resolution

    def is_free(self, x, y, radius=ROBOT_RADIUS):
        return self.grid.is_free(x, y, radius)

    def raycast(self, x, y, yaw, rmin=SCAN_MIN, rmax=SCAN_MAX):
        """360 ranges from pose (x, y, yaw) in the map frame.  inf where nothing hit."""
        res = self.grid.resolution
        step = res * 0.4
        distances = np.arange(rmin, rmax, step, dtype=np.float32)          # (S,)
        angles = yaw + BEAM_OFFSETS                                          # (B,)
        dx = np.cos(angles)[:, None] * distances[None, :]                   # (B, S)
        dy = np.sin(angles)[:, None] * distances[None, :]
        cols = ((x + dx - self.grid.origin[0]) / res).astype(np.int32)
        rows = ((y + dy - self.grid.origin[1]) / res).astype(np.int32)
        inside = (cols >= 0) & (rows >= 0) & (cols < self.occ.shape[1]) & (rows < self.occ.shape[0])
        hit = np.zeros(cols.shape, dtype=bool)
        hit[inside] = self.occ[rows[inside], cols[inside]]
        hit |= ~inside                                                      # off-grid counts as a wall
        first = np.argmax(hit, axis=1)                                      # first True index (0 if none)
        has_hit = hit[np.arange(hit.shape[0]), first]
        ranges = distances[first]
        return np.where(has_hit, ranges, np.inf).astype(np.float32)

    # ---- obstacle variants -------------------------------------------------------
    def with_boxes(self, boxes):
        """Return a copy with extra axis-aligned WORLD-frame boxes rasterised in.

        boxes: iterable of (cx, cy, sx, sy) in world metres (the same numbers that
        eval/bake_variants.py writes into the Isaac variant scenes).
        """
        new = FactoryMap(GridMap(self.occ.copy(), self.grid.resolution, self.grid.origin))
        for cx, cy, sx, sy in boxes:
            self._stamp_box(new.occ, cx, cy, sx, sy)
        return new

    def _stamp_box(self, occ, cx, cy, sx, sy):
        # map-frame bounding box of the rotated world box
        corners_w = [(cx - sx / 2, cy - sy / 2), (cx + sx / 2, cy - sy / 2),
                     (cx - sx / 2, cy + sy / 2), (cx + sx / 2, cy + sy / 2)]
        corners_m = [frames.world_to_map(x, y)[:2] for x, y in corners_w]
        xs = [p[0] for p in corners_m]
        ys = [p[1] for p in corners_m]
        res = self.grid.resolution
        c0, r0 = self.grid.world_to_cell(min(xs), min(ys))
        c1, r1 = self.grid.world_to_cell(max(xs), max(ys))
        c0, r0 = max(int(c0) - 1, 0), max(int(r0) - 1, 0)
        c1 = min(int(c1) + 2, occ.shape[1])
        r1 = min(int(r1) + 2, occ.shape[0])
        if c1 <= c0 or r1 <= r0:
            return
        rows, cols = np.mgrid[r0:r1, c0:c1]
        mx = self.grid.origin[0] + (cols + 0.5) * res
        my = self.grid.origin[1] + (rows + 0.5) * res
        wx, wy = _vec_map_to_world(mx, my)
        inside = (np.abs(wx - cx) <= sx / 2) & (np.abs(wy - cy) <= sy / 2)
        occ[r0:r1, c0:c1] |= inside


def _vec_map_to_world(mx, my):
    """Vectorised atomlib.frames.map_to_world (the scalar one is math-based)."""
    import math
    th = math.radians(frames.MAP_ALIGN_THETA_DEG)
    c, s = math.cos(th), math.sin(th)
    dx = mx - frames.ROOM_CENTER_IN_MAP[0]
    dy = my - frames.ROOM_CENTER_IN_MAP[1]
    wx = c * dx + s * dy + frames.ROOM_CENTER_WORLD[0]
    wy = -s * dx + c * dy + frames.ROOM_CENTER_WORLD[1]
    return wx, wy
