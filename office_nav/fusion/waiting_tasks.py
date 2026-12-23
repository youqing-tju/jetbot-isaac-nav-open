"""Supplement randomized suites with aisles that need a safe passage window."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from office_nav.fusion.randomized_tasks import (
    BOUNDS, CART_SIZE, check_split_isolation, read_bank, write_bank,
)
from office_nav.fusion.scenario_geometry import build_grid, find_route


POCKETS = {
    # Center in meters, corridor half-width, bay half-width, and bay side.
    "train": (0.25, 0.0, .35, .51, 1),
    "validation": (1.08, .18, .36, .50, -1),
    "test": (-1.26, -.24, .34, .52, 1),
}


def cart_box(center, size):
    x, y = center
    width, depth = size[:2]
    return x - width / 2, y - depth / 2, x + width / 2, y + depth / 2


def _pocket_layout(split):
    x, y, half, bay_half, side = POCKETS[split]
    xmin, ymin, xmax, ymax = BOUNDS
    left, right = x - bay_half, x + bay_half
    if side > 0:
        boxes = [[xmin,ymin,xmax,y-half], [xmin,y+half,left,ymax], [right,y+half,xmax,ymax],
                 [left,y+1.31,right,ymax]]
    else:
        boxes = [[xmin,y+half,xmax,ymax], [xmin,ymin,left,y-half], [right,ymin,xmax,y-half],
                 [left,ymin,right,y-1.31]]
    return {"bounds": list(BOUNDS), "boxes": boxes}


def add_waiting_tasks(bank, *, seed, count):
    if count <= 0:
        raise ValueError("Waiting suite size must be positive")
    split = bank["split"]
    name = f"lab-{split}-passing-bay"
    if name in bank["layouts"]:
        raise ValueError("The bank already contains waiting tasks")
    rng = np.random.default_rng(seed)
    layout = _pocket_layout(split)
    bounds, boxes = layout["bounds"], layout["boxes"]
    x, y, _, _, side = POCKETS[split]
    clear = build_grid(bounds, boxes, clearance_m=.17)
    tasks = []
    for _ in range(30 * count):
        direction = int(rng.choice((-1, 1)))
        start = [x - direction * rng.uniform(1.08,1.37), y + rng.uniform(-.085,.085)]
        goal = [x + direction * rng.uniform(1.58,2.02), y + rng.uniform(-.09,.09)]
        center = [x + rng.uniform(-.025,.025), y + rng.uniform(-.015,.015)]
        park = [center[0], y + side * rng.uniform(.86,.98)]
        parked = build_grid(bounds, [*boxes, cart_box(park,CART_SIZE)], clearance_m=.17)
        blocked = build_grid(bounds, [*boxes, cart_box(center,CART_SIZE)], clearance_m=.12)
        empty_route = find_route(clear, start, goal)
        open_route = find_route(parked, start, goal)
        if not empty_route or not open_route or find_route(blocked,start,goal) is not None:
            continue
        enter = rng.uniform(0,.22)
        transit = abs(park[1] - center[1]) / rng.uniform(.45,.60)
        dwell = rng.uniform(3.8,7.1)
        block_s = enter + transit
        heading = 0 if direction > 0 else 180
        tasks.append({
            "id": f"{split}-cart-wait-{len(tasks)+1:04d}", "seed": int(rng.integers(2**63)),
            "family": "cart", "layout_id": name, "route_family": f"{name}/controlled-crossing",
            "start_xy": start, "goal_xy": goal, "start_yaw_deg": heading+rng.uniform(-8,8),
            "goal_yaw_deg": heading+rng.uniform(-75,75), "max_steps": 800,
            "reference_xy": [list(p) for p in empty_route],
            "open_route_xy": [list(p) for p in open_route],
            "reference_length_m": sum(np.linalg.norm(np.subtract(a,b)) for a,b in zip(empty_route,empty_route[1:])),
            "obstacle": None, "cart_box_separation_m": None, "requires_clearance_window": True,
            "cart": {"park_xy": park, "block_xy": center, "exit_xy": park, "size": list(CART_SIZE),
                     "yaw_deg": 0, "enter_s": enter, "block_s": block_s,
                     "leave_s": block_s+dwell, "clear_s": block_s+dwell+transit},
        })
        if len(tasks) == count:
            break
    if len(tasks) != count:
        raise RuntimeError(f"Only {len(tasks)} of {count} waiting episodes were certified")
    original_cart = [task for task in bank["tasks"] if task["family"] == "cart"]
    cart_weight = sum(task["sample_weight"] for task in original_cart) / (len(original_cart) + count)
    return {
        **bank, "waiting_seed": seed, "layouts": {**bank["layouts"], name: layout},
        "tasks": [dict(task, sample_weight=cart_weight) if task["family"]=="cart" else task
                  for task in bank["tasks"]] + [dict(task, sample_weight=cart_weight) for task in tasks],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=202612053)
    args = parser.parse_args()
    suites = []
    for index, (split, count) in enumerate((("train", 48), ("validation", 8), ("test", 12))):
        bank = read_bank(args.base / f"{split}.json", expected_split=split)
        suites.append(add_waiting_tasks(bank, seed=args.seed+index, count=count))
    check_split_isolation(*suites)
    for suite in suites:
        write_bank(args.out / f"{suite['split']}.json", suite)
        print(suite["split"], len(suite["tasks"]), sum(bool(t.get("requires_clearance_window")) for t in suite["tasks"]))


if __name__ == "__main__":
    main()
