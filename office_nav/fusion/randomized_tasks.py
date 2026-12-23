"""Materialize seeded, physically feasible Lab navigation tasks."""

from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path

import numpy as np

from office_nav.fusion.scenario_geometry import build_grid, find_route, segment_clear


FAMILIES = ("stop", "box", "cart", "combined", "route")
TRAIN_WEIGHTS = (20, 25, 25, 20, 10)
SCHEMA = "jetbot-randomized-v1"
BOUNDS = (-4.8, -2.0, 4.8, 2.0)
CART_SIZE = (0.62, 0.42, 0.96)
CLEARANCE = 0.17
LAYOUTS = {
    "train": {
        "lab-straight": [(-4.8, -2, 4.8, -0.82), (-4.8, 0.82, 4.8, 2)],
        "lab-chicane": [(-1.7, -0.20, -1.52, 2), (1.45, -2, 1.62, 0.32)],
        "lab-cross": [(-2.65, -2, -0.75, -0.68), (1.20, 0.64, 2.76, 2)],
    },
    "validation": {
        "lab-offset-passage": [(-2.12, -2, -1.85, 0.31), (1.36, -0.24, 1.62, 2)],
        "lab-asymmetric-islands": [(-2.86, 0.21, -1.28, 1.30), (0.51, -1.75, 1.88, -0.39)],
    },
    "test": {
        "lab-split-passage": [(-2.72, -2, -2.49, 0.55), (0.46, -0.82, 0.69, 2), (2.83, -2, 3.08, 0.18)],
        "lab-wide-turn": [(-2.49, 0.36, -0.56, 2), (0.32, -2, 2.51, -0.48)],
    },
}
LENGTHS = {
    "stop": (0.35, 1.60), "box": (1.85, 4.50), "cart": (1.90, 5.70),
    "combined": (3.90, 8.40), "route": (3.50, 10.80),
}


def _rect(center, size):
    half = np.asarray(size)[:2] / 2
    return tuple(np.r_[center - half, center + half])


def _distance(a, b):
    return math.hypot(max(a[0] - b[2], b[0] - a[2], 0), max(a[1] - b[3], b[1] - a[3], 0))


def _clear_rect(rect, walls, margin=0.04):
    return (
        all(rect[i] - BOUNDS[i] >= margin and BOUNDS[i+2] - rect[i+2] >= margin for i in (0, 1))
        and all(_distance(rect, wall) >= margin for wall in walls)
    )


def _along_route(route, fraction):
    deltas = np.diff(route, axis=0)
    lengths = np.linalg.norm(deltas, axis=1)
    cumulative = np.r_[0.0, np.cumsum(lengths)]
    distance = fraction * cumulative[-1]
    index = int(np.searchsorted(cumulative, distance, side="right") - 1)
    heading = deltas[index] / lengths[index]
    return route[index] + (distance - cumulative[index]) * heading, heading


def _place_box(route, fraction, walls, rng):
    center, heading = _along_route(route, fraction)
    center += np.array((-heading[1], heading[0])) * rng.uniform(-0.11, 0.11)
    size = np.array((rng.uniform(.23, .42), rng.uniform(.23, .40), rng.uniform(.08, .15)))
    rect = _rect(center, size)
    if not _clear_rect(rect, walls):
        return None, None
    return {"kind": "box", "center": [*center.tolist(), size[2] / 2], "size": size.tolist()}, rect


def _place_cart(route, fraction, walls, rng):
    block, heading = _along_route(route, fraction)
    axis = int(abs(heading[0]) > abs(heading[1]))
    offset = np.zeros(2)
    offset[axis] = float(rng.choice((-1, 1))) * rng.uniform(.65, 1.12)
    park = block + offset
    exit_park = block - offset if rng.random() < .40 else park
    poses = np.vstack([park, block, exit_park])
    half = np.asarray(CART_SIZE[:2]) / 2
    sweep = tuple(np.r_[poses.min(axis=0) - half, poses.max(axis=0) + half])
    if not _clear_rect(sweep, walls):
        return None, None, None
    speed = rng.uniform(.24, .56)
    enter = rng.uniform(0.0, 8.0)
    block_s = enter + math.dist(park, block) / speed
    leave = block_s + (rng.uniform(2.0, 7.0) if np.array_equal(park, exit_park) else 0.0)
    clear = leave + math.dist(block, exit_park) / speed
    return {
        "park_xy": park.tolist(), "block_xy": block.tolist(), "exit_xy": exit_park.tolist(),
        "size": list(CART_SIZE), "yaw_deg": 0.0, "enter_s": enter, "block_s": block_s,
        "leave_s": leave, "clear_s": clear, "swept_xy_bounds": list(sweep),
    }, sweep, _rect(exit_park, CART_SIZE)


def _candidate(layout_id, walls, grid, cells, family, rng):
    start, goal = (grid.cell_to_world(*cell) for cell in cells[rng.integers(len(cells), size=2)])
    low, high = LENGTHS[family]
    if not 0.65 * low < math.dist(start, goal) <= high:
        return None, "start_goal_spacing"
    route = find_route(grid, start, goal)
    if route is None:
        return None, "static_connectivity"
    reference = sum(math.dist(a, b) for a, b in zip(route, route[1:]))
    if not low <= reference <= high or (family == "route" and len(route) < 4):
        return None, "route_shape"

    box, cart, box_rect, cart_sweep, cart_park = None, None, None, None, None
    first = rng.uniform(.26, .37)
    second = rng.uniform(.64, .76)
    if rng.random() < .50:
        first, second = second, first
    if family in ("box", "combined"):
        fraction = rng.uniform(.36, .64) if family == "box" else first
        box, box_rect = _place_box(route, fraction, walls, rng)
        if box is None:
            return None, "box_placement"
    if family in ("cart", "combined"):
        fraction = rng.uniform(.37, .63) if family == "cart" else second
        cart, cart_sweep, cart_park = _place_cart(route, fraction, walls, rng)
        if cart is None:
            return None, "cart_sweep"
    separation = _distance(box_rect, cart_sweep) if box and cart else None
    if separation is not None and separation < .80:
        return None, "obstacle_spacing"

    additions = [rect for rect in (box_rect, cart_park) if rect is not None]
    after = route
    if additions:
        after_grid = build_grid(BOUNDS, [*walls, *additions], clearance_m=CLEARANCE, resolution=.08)
        after = find_route(after_grid, start, goal)
        if after is None:
            return None, "open_connectivity"
    if box_rect is not None and len(route) == 2 and segment_clear(after_grid, start, goal):
        return None, "box_outside_track"
    a, b = route[:2]
    heading = math.degrees(math.atan2(b[1] - a[1], b[0] - a[0]))
    yaw = heading + rng.uniform(-24, 24)
    goal_yaw = heading + rng.uniform(-55, 55) if rng.random() < .5 else rng.uniform(-180, 180)
    return {
        "family": family, "layout_id": layout_id, "route_family": f"{layout_id}/{family}",
        "start_xy": list(start), "goal_xy": list(goal), "start_yaw_deg": yaw,
        "goal_yaw_deg": goal_yaw, "reference_xy": [list(p) for p in route],
        "open_route_xy": [list(p) for p in after], "reference_length_m": reference,
        "max_steps": math.ceil(10 * (reference / .095 + 24)),
        "obstacle": box, "cart": cart, "cart_box_separation_m": separation,
    }, None


def generate_bank(split, *, seed, per_family=12, counts=None):
    if split not in LAYOUTS:
        raise ValueError(f"Unsupported task split {split}")
    if counts is None:
        counts = dict.fromkeys(FAMILIES, per_family)
    if set(counts) != set(FAMILIES) or any(n <= 0 for n in counts.values()):
        raise ValueError("Each task family must have a positive count")
    rng = np.random.default_rng(seed)
    layouts = LAYOUTS[split]
    layout_ids = tuple(layouts)
    grids = {name: build_grid(BOUNDS, walls, clearance_m=CLEARANCE, resolution=.08)
             for name, walls in layouts.items()}
    cells = {name: np.argwhere(~grid.occ)[:, ::-1] for name, grid in grids.items()}
    tasks, seen, rejection = [], set(), Counter()
    for family, family_weight in zip(FAMILIES, TRAIN_WEIGHTS):
        count = counts[family]
        accepted = 0
        for _ in range(1200 + count * 200):
            row_seed = int(rng.integers(2**63))
            row_rng = np.random.default_rng(row_seed)
            name = layout_ids[int(row_rng.integers(len(layout_ids)))]
            task, reason = _candidate(name, layouts[name], grids[name], cells[name], family, row_rng)
            if task is None:
                rejection[reason] += 1
                continue
            poses = tuple(sorted((tuple(task["start_xy"]), tuple(task["goal_xy"]))))
            key = (name, *poses)
            if key in seen:
                rejection["duplicate_start_goal"] += 1
                continue
            seen.add(key)
            accepted += 1
            task.update(id=f"{split}-{family}-{accepted:04d}", seed=row_seed,
                        sample_weight=family_weight / count)
            tasks.append(task)
            if accepted == count:
                break
        else:
            raise RuntimeError(f"Could only generate {accepted}/{count} {split}/{family}: {dict(rejection)}")
    return {
        "schema": SCHEMA, "split": split, "seed": seed,
        "layouts": {name: {"bounds": list(BOUNDS), "boxes": [list(b) for b in walls]}
                    for name, walls in layouts.items()},
        "tasks": tasks, "rejected": dict(rejection),
    }


def check_split_isolation(*banks):
    families, layouts = set(), set()
    for bank in banks:
        group = {task["route_family"] for task in bank["tasks"]}
        if not group.isdisjoint(families):
            raise ValueError("Overlapping route family across task splits")
        layout_ids = set(bank["layouts"])
        if not layout_ids.isdisjoint(layouts):
            raise ValueError("Overlapping layout across task splits")
        families.update(group)
        layouts.update(layout_ids)


def write_bank(path, bank):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(bank, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def read_bank(path, *, expected_split):
    bank = json.loads(Path(path).read_text(encoding="utf-8"))
    if bank.get("schema") != SCHEMA or bank.get("split") != expected_split:
        raise ValueError(f"Expected {SCHEMA} split {expected_split}")
    tasks = bank["tasks"]
    if not tasks or len({task["id"] for task in tasks}) != len(tasks):
        raise ValueError("Task IDs must be unique and the task list nonempty")
    if any(task["layout_id"] not in bank["layouts"] or task["family"] not in FAMILIES for task in tasks):
        raise ValueError("Unknown layout or task family")
    return bank


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--seed", default=20261205, type=int)
    parser.add_argument("--training-scale", default=8, type=int)
    args = parser.parse_args()
    training = dict(zip(FAMILIES, [w * args.training_scale for w in TRAIN_WEIGHTS]))
    banks = [
        generate_bank("train", seed=args.seed, counts=training),
        generate_bank("validation", seed=args.seed + 1, per_family=12),
        generate_bank("test", seed=args.seed + 2, per_family=20),
    ]
    check_split_isolation(*banks)
    for bank in banks:
        write_bank(args.out / f"{bank['split']}.json", bank)
        print(bank["split"], len(bank["tasks"]), Counter(task["layout_id"] for task in bank["tasks"]))


if __name__ == "__main__":
    main()
