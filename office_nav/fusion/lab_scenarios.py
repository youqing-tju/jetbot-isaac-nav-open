"""Precomputed layout slots, timed carts and static distance fields for Lab."""

from __future__ import annotations

import math

import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
import torch

from .geometry import box_circle_clearance
from .route_guidance import RouteGuide
from .scenario_geometry import build_grid


RESOLUTION_M = 0.08


def cart_xy_at(positions, times, elapsed):
    park, block, exit_pos = positions.unbind(dim=1)
    enter_s, block_s, leave_s, clear_s = times.unbind(dim=1)
    into = ((elapsed - enter_s) / (block_s - enter_s).clamp_min(1e-6)).clamp(0, 1)
    out = ((elapsed - leave_s) / (clear_s - leave_s).clamp_min(1e-6)).clamp(0, 1)
    return torch.lerp(torch.lerp(park, block, into[:, None]), exit_pos, out[:, None])


def _distance_fields(layout, goals):
    grid = build_grid(layout["bounds"], layout["boxes"], clearance_m=.17, resolution=RESOLUTION_M)
    free = ~grid.occ
    height, width = free.shape
    y, x = np.nonzero(free)
    edges, neighbors, cost = [], [], []
    for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
        ny, nx = y + dy, x + dx
        valid = (ny < height) & (nx >= 0) & (nx < width)
        a, b, c, d = y[valid], x[valid], ny[valid], nx[valid]
        clear = free[c,d] & free[a,d] & free[c,b]
        edges.extend((a[clear] * width + b[clear]).tolist())
        neighbors.extend((c[clear] * width + d[clear]).tolist())
        cost.extend([RESOLUTION_M * math.hypot(dx,dy)] * int(clear.sum()))
    links = csr_matrix((cost, (edges, neighbors)), shape=(height * width, height * width))
    indexes = []
    for goal in goals:
        col, row = (math.floor(value) for value in grid.world_to_cell(*goal))
        if not free[row, col]:
            raise ValueError("Braking goal lies outside the static navigation grid")
        indexes.append(row * width + col)
    distances = dijkstra(links, directed=False, indices=indexes).reshape(-1, height, width)
    result = distances.astype(np.float32)
    for field in result:
        invalid = ~np.isfinite(field)
        nearest = distance_transform_edt(invalid, return_distances=False, return_indices=True)
        field[invalid] = field[tuple(nearest[:, invalid])]
    return result, grid.origin


class LabScenarios:
    def __init__(self, bank, num_envs, *, seed, device, layout=None):
        tasks = bank["tasks"]
        layouts = bank["layouts"]
        names = [layout] if layout is not None else list(layouts)
        if any(name not in layouts for name in names) or num_envs < len(names):
            raise ValueError("At least one environment is required for each assigned layout")
        self.tasks = tasks
        totals = np.asarray([sum(task["sample_weight"] for task in tasks if task["layout_id"] == name)
                             for name in names], dtype=float)
        if (totals <= 0).any():
            raise ValueError("No tasks for one of the installed layouts")
        quota = (num_envs - len(names)) * totals / totals.sum()
        count = np.floor(quota).astype(int) + 1
        for index in np.argsort(-(quota % 1), kind="stable")[:num_envs - int(count.sum())]:
            count[index] += 1
        self.slot_layouts = [name for name, slots in zip(names,count) for _ in range(slots)]
        self.slot_walls = [layouts[name]["boxes"] for name in self.slot_layouts]
        self.rng = torch.Generator(device=device).manual_seed(seed)
        self.weights = torch.tensor(
            [[task["sample_weight"] if task["layout_id"] == name else 0 for task in tasks]
             for name in self.slot_layouts], dtype=torch.float32, device=device
        )
        max_boxes = max(1, max(map(len, self.slot_walls)))
        wall_array = torch.zeros((num_envs, max_boxes, 4), device=device)
        self.wall_valid = torch.zeros((num_envs, max_boxes), dtype=torch.bool, device=device)
        for index, walls in enumerate(self.slot_walls):
            if walls:
                wall_array[index, :len(walls)] = torch.tensor(walls, device=device)
                self.wall_valid[index, :len(walls)] = True
        self.wall_centers = (wall_array[..., :2] + wall_array[..., 2:]) / 2
        self.wall_sizes = wall_array[..., 2:] - wall_array[..., :2]
        self.guide = RouteGuide(
            [task["reference_xy"] for task in tasks],
            [math.radians(task["goal_yaw_deg"]) for task in tasks], device=device,
        )

        fields, origins = [None] * len(tasks), [None] * len(tasks)
        for name, geometry in layouts.items():
            indexes = [i for i, task in enumerate(tasks) if task["layout_id"] == name]
            if not indexes:
                continue
            distances, origin = _distance_fields(geometry, [tasks[i]["goal_xy"] for i in indexes])
            for i, field in zip(indexes, distances):
                fields[i], origins[i] = field, origin
        self.distances = torch.as_tensor(np.stack(fields), device=device)
        self.origins = torch.tensor(origins, device=device, dtype=torch.float32)
        positions, times, active = [], [], []
        for task in tasks:
            cart = task["cart"]
            active.append(cart is not None)
            positions.append([cart[key] for key in ("park_xy", "block_xy", "exit_xy")]
                             if cart else [[0, 0]] * 3)
            times.append([cart[key] for key in ("enter_s", "block_s", "leave_s", "clear_s")]
                         if cart else [0, 0, 0, 0])
        self.cart_xy = torch.tensor(positions, device=device, dtype=torch.float32)
        self.cart_times = torch.tensor(times, device=device, dtype=torch.float32)
        self.cart_active = torch.tensor(active, device=device)

    def choose(self, slots, fixed=-1):
        if isinstance(fixed, int) and fixed < 0:
            return torch.multinomial(self.weights[slots], 1, generator=self.rng).squeeze(1)
        if isinstance(fixed, int):
            selected = torch.full_like(slots, fixed)
        else:
            selected = torch.as_tensor(fixed, device=slots.device, dtype=torch.long)[slots]
        if (self.weights[slots, selected] == 0).any():
            raise ValueError("Fixed task does not match the slot layout")
        return selected

    def cart_position(self, ids, elapsed):
        xy = cart_xy_at(self.cart_xy[ids], self.cart_times[ids], elapsed)
        z = torch.where(self.cart_active[ids], 0.48, -5.0)
        return torch.cat((xy, z[:, None]), dim=1)

    def distance(self, ids, xy):
        _, h, w = self.distances.shape
        coordinates = (xy - self.origins[ids]) / RESOLUTION_M - .5
        column = coordinates[:, 0].clamp(0, w - 1)
        row = coordinates[:, 1].clamp(0, h - 1)
        x0, y0 = column.long().clamp_max(w - 2), row.long().clamp_max(h - 2)
        dx, dy = column - x0, row - y0
        low = torch.lerp(self.distances[ids, y0, x0], self.distances[ids, y0, x0 + 1], dx)
        high = torch.lerp(self.distances[ids, y0 + 1, x0], self.distances[ids, y0 + 1, x0 + 1], dx)
        return torch.lerp(low, high, dy)

    def wall_clearance(self, xy, radius):
        return box_circle_clearance(
            xy[:, None], self.wall_centers, self.wall_sizes, radius, self.wall_valid,
        ).amin(dim=1)
