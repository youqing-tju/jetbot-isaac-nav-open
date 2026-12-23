# -*- coding: utf-8 -*-
"""Occupancy map loading shared by the 2D trainer and the eval/plot tools.

The map files are the slam_toolbox map_saver products (trinary PGM + YAML).  Cell
convention inside this module is always "y-up": row 0 of the returned grid is the
lowest y of the map (the map_saver PGM stores row 0 at the top, so it is flipped).

Unknown cells (PGM grey, ROS occupancy -1) are treated as occupied by default: the
factory map was verified against ground truth, so grey means "outside the room" and
must stay solid for planning and ray-casting.
"""
import numpy as np
import yaml


class GridMap:
    """Boolean occupancy grid with map-frame metric coordinates."""

    def __init__(self, occ, resolution, origin):
        # occ[r, c] == True means occupied; row 0 is the lowest y (y-up).
        self.occ = np.ascontiguousarray(occ, dtype=bool)
        self.resolution = float(resolution)
        self.origin = (float(origin[0]), float(origin[1]))

    @property
    def shape(self):
        return self.occ.shape  # (rows, cols) = (y cells, x cells)

    # ---- coordinate conversion -------------------------------------------------
    def world_to_cell(self, x, y):
        """map-frame metres -> fractional (col, row)."""
        return ((x - self.origin[0]) / self.resolution,
                (y - self.origin[1]) / self.resolution)

    def cell_to_world(self, col, row):
        """(col, row) cell indices -> map-frame metres at the cell centre."""
        return (self.origin[0] + (col + 0.5) * self.resolution,
                self.origin[1] + (row + 0.5) * self.resolution)

    # ---- queries ---------------------------------------------------------------
    def occupied_at(self, x, y):
        """True when the metric point falls in an occupied (or off-grid) cell."""
        c, r = self.world_to_cell(x, y)
        ci, ri = int(c), int(r)
        if ci < 0 or ri < 0 or ci >= self.occ.shape[1] or ri >= self.occ.shape[0]:
            return True
        return bool(self.occ[ri, ci])

    def is_free(self, x, y, radius=0.0):
        """True when a disc of `radius` around (x, y) touches no occupied cell."""
        c, r = self.world_to_cell(x, y)
        reach = int(np.ceil(radius / self.resolution)) if radius > 0 else 0
        ci, ri = int(c), int(r)
        c0, c1 = max(ci - reach, 0), min(ci + reach + 1, self.occ.shape[1])
        r0, r1 = max(ri - reach, 0), min(ri + reach + 1, self.occ.shape[0])
        if c1 <= c0 or r1 <= r0:
            return False  # fully off-grid
        if not self.occ[r0:r1, c0:c1].any():
            # corners of the AABB may still be outside the disc; the AABB is at most
            # (sqrt2-1)*radius too conservative, acceptable at 0.05 m resolution.
            return True
        if radius <= 0:
            return False
        # precise check: distance from (x, y) to each occupied cell centre
        rows, cols = np.nonzero(self.occ[r0:r1, c0:c1])
        wx = self.origin[0] + (cols + c0 + 0.5) * self.resolution
        wy = self.origin[1] + (rows + r0 + 0.5) * self.resolution
        dist = np.hypot(wx - x, wy - y) - self.resolution * 0.5
        return bool((dist > radius).all())

    def inflated(self, radius):
        """Return a boolean grid where occupied cells are grown by `radius` metres."""
        reach = int(np.ceil(radius / self.resolution))
        padded = np.pad(self.occ, reach, constant_values=True)
        out = np.zeros_like(self.occ)
        yy, xx = np.mgrid[-reach:reach + 1, -reach:reach + 1]
        disc = (xx * self.resolution) ** 2 + (yy * self.resolution) ** 2 <= radius ** 2
        for dr in range(-reach, reach + 1):
            for dc in range(-reach, reach + 1):
                if disc[dr + reach, dc + reach]:
                    out |= padded[reach + dr:reach + dr + self.occ.shape[0],
                                  reach + dc:reach + dc + self.occ.shape[1]]
        return out


def read_pgm(path):
    """Binary P5 PGM -> (pixels[row0=top], maxval)."""
    with open(path, 'rb') as fh:
        data = fh.read()
    parts = data.split(b'\n', 3)
    if parts[0].strip() != b'P5':
        raise ValueError(f'{path}: only binary P5 PGM is supported')
    width, height = (int(v) for v in parts[1].split())
    maxval = int(parts[2])
    pixels = np.frombuffer(parts[3][:width * height], dtype=np.uint8).reshape(height, width)
    return pixels, maxval


def load_map(yaml_path, unknown_is_occupied=True):
    """Load a map_saver YAML (+ its PGM) into a GridMap (y-up rows)."""
    import os
    with open(yaml_path, encoding='utf-8') as stream:
        meta = yaml.safe_load(stream)
    if int(meta.get('negate', 0)) != 0:
        raise ValueError(f'{yaml_path}: negate!=0 maps are not supported')
    pgm_path = meta['image']
    if not os.path.isabs(pgm_path):
        pgm_path = os.path.join(os.path.dirname(os.path.abspath(yaml_path)), pgm_path)
    pixels, _ = read_pgm(pgm_path)
    occ_thresh = float(meta.get('occupied_thresh', 0.65))
    free_thresh = float(meta.get('free_thresh', 0.196))
    free_cut = 255.0 * (1.0 - free_thresh)      # pixel >  free_cut -> free
    occ_cut = 255.0 * (1.0 - occ_thresh)        # pixel <  occ_cut  -> occupied
    occ = pixels < occ_cut
    if unknown_is_occupied:
        occ |= pixels <= free_cut               # grey (unknown) becomes solid
    occ = np.flipud(occ)                        # y-up
    return GridMap(occ, meta['resolution'], meta['origin'])
