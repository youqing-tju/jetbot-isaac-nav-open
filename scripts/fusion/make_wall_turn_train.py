"""Sample new guided training turns near static geometry without movable obstacles."""

import argparse
import math
from pathlib import Path

import numpy as np

from office_nav.fusion.randomized_tasks import generate_bank, write_bank


def goal_clearance(point, layout):
    x, y = point
    left, bottom, right, top = layout["bounds"]
    outer = min(x - left, right - x, y - bottom, top - y) - .05
    wall = [math.hypot(max(l - x, x - r, 0.), max(b - y, y - t, 0.))
            for l, b, r, t in layout["boxes"]]
    return min([outer, *wall]) - .12


def make_bank(seed, per_layout):
    rng = np.random.default_rng(seed)
    bank = generate_bank("train", seed=seed, counts={"stop": 3, "box": 210, "cart": 3, "combined": 3, "route": 48})
    rows = []
    for layout, geometry in bank["layouts"].items():
        pool = [task for task in bank["tasks"] if task["layout_id"] == layout
                and task["family"] in ("box", "route") and task["reference_length_m"] <= 5.7
                and .13 <= goal_clearance(task["goal_xy"], geometry) <= .50]
        # Preserve route turns as well as oblique approaches on a straight aisle.
        pool.sort(key=lambda task: (-len(task["reference_xy"]), task["seed"]))
        if len(pool) < per_layout:
            raise ValueError(f"Only {len(pool)} eligible guided turns for {layout}")
        for ordinal, task in enumerate(pool[:per_layout]):
            path = task["reference_xy"]
            first, second = path[:2]
            yaw = math.degrees(math.atan2(second[1] - first[1], second[0] - first[0]))
            start_yaw = yaw + (-1 if ordinal % 2 else 1) * float(rng.uniform(21., 54.))
            rows.append(dict(task, id=f"train-wall-turn-{layout}-{ordinal:03d}", family="route",
                             route_family=f"{layout}/wall-turn", obstacle=None, open_route_xy=path,
                             start_yaw_deg=start_yaw, sample_weight=1.))
    return dict(bank, tasks=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=6217)
    parser.add_argument("--per-layout", type=int, default=16)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    write_bank(args.out, make_bank(args.seed, args.per_layout))
