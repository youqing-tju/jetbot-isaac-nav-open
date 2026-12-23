"""Conservative 2D feasibility checks for recorded navigation worlds."""

from __future__ import annotations

import math

import numpy as np

from atomlib.mapio import GridMap
from rl2d.spawn import astar


def build_grid(bounds, boxes, *, clearance_m=0.15, resolution=0.05):
    """Rasterize XY AABBs with room for the footprint and a full cell."""
    xmin, ymin, xmax, ymax = bounds
    if not (xmin < xmax and ymin < ymax and clearance_m >= 0 and resolution > 0):
        raise ValueError("Invalid raster bounds, clearance or resolution")
    x = xmin + resolution * (0.5 + np.arange(math.ceil((xmax - xmin) / resolution)))
    y = ymin + resolution * (0.5 + np.arange(math.ceil((ymax - ymin) / resolution)))
    x, y = x[None, :], y[:, None]
    padding = clearance_m + resolution / math.sqrt(2)
    occupied = (
        (x - xmin <= padding) | (xmax - x <= padding)
        | (y - ymin <= padding) | (ymax - y <= padding)
    )
    for left, bottom, right, top in boxes:
        dx = np.maximum(np.maximum(left - x, x - right), 0.0)
        dy = np.maximum(np.maximum(bottom - y, y - top), 0.0)
        occupied |= dx ** 2 + dy ** 2 <= padding ** 2
    return GridMap(occupied, resolution, (xmin, ymin))


def segment_clear(grid, start, goal):
    """Check the inflated grid along a metric segment, including endpoints."""
    samples = 1 + math.ceil(math.dist(start, goal) / (grid.resolution / 4))
    points = np.linspace(start, goal, max(2, samples))
    columns, rows = np.floor(
        (points - grid.origin) / grid.resolution
    ).astype(int).T
    height, width = grid.shape
    inside = (0 <= columns) & (columns < width) & (0 <= rows) & (rows < height)
    return bool(inside.all() and not grid.occ[rows, columns].any())


def _cell(grid, point):
    return tuple(math.floor(value) for value in grid.world_to_cell(*point))


def find_route(grid, start, goal):
    """Return an A* route shortened only by checked visibility or None."""
    start, goal = tuple(start), tuple(goal)
    if segment_clear(grid, start, goal):
        return [start, goal]
    cells = astar(grid.occ, _cell(grid, start), _cell(grid, goal))
    if not cells:
        return None
    points = [start, *(grid.cell_to_world(*cell) for cell in cells), goal]
    result = [start]
    index = 0
    final = len(points) - 1
    while index < final:
        next_index = index + 1
        for candidate in range(final, index, -1):
            if segment_clear(grid, points[index], points[candidate]):
                next_index = candidate
                break
        else:
            return None
        result.append(points[next_index])
        index = next_index
    return result


def passable_sides(grid, start, goal, box, *, travel_axis):
    """Determine which sides permit a path across the box center plane."""
    lateral_axis = 1 - travel_axis
    center = ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)
    toward = goal[travel_axis] - start[travel_axis]
    if (start[travel_axis] - center[travel_axis]) * (goal[travel_axis] - center[travel_axis]) >= 0:
        return ()
    plane = _cell(grid, center)[travel_axis]
    lateral = (np.arange(grid.shape[travel_axis]) + 0.5) * grid.resolution
    lateral += grid.origin[lateral_axis]
    # A positive y heading has left in -x. A positive x heading has left in +y.
    left_sign = math.copysign(1, toward) * (1 if travel_axis == 0 else -1)
    signed_offset = (lateral - center[lateral_axis]) * left_sign
    result = []
    for side, sign in (("left", 1), ("right", -1)):
        occupied = grid.occ.copy()
        cut = occupied[plane, :] if travel_axis == 1 else occupied[:, plane]
        cut |= signed_offset * sign <= 0
        if astar(occupied, _cell(grid, start), _cell(grid, goal)) is not None:
            result.append(side)
    return tuple(result)
