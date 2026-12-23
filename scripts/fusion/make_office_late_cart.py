"""Prepare late-entry cart training in southern Office aisles."""

import argparse
import json
from pathlib import Path

import numpy as np

from office_nav.fusion.office_scenarios import office_cart_timeline
from office_nav.fusion.office_task_bank import box_bounds, separation
from office_nav.fusion.scenario_geometry import build_grid, segment_clear


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--colliders", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=7117)
    args = parser.parse_args()
    snapshot = json.loads(args.colliders.read_text(encoding="utf-8"))
    fixed = [(*obj["min"][:2], *obj["max"][:2]) for obj in snapshot["objects"]
             if not obj["prim"].startswith("/World/StaticObstacles/")]
    training_bounds = (-3.98, -15.70, 5.95, -9.22)
    size = (.62, .42, .96)
    grid = build_grid(training_bounds, fixed, clearance_m=.17, resolution=.04)
    rng = np.random.default_rng(args.seed)
    stations = ((1.04, -10.80, -1), (3.70, -10.66, 1), (.62, -13.60, -1),
                (1.04, -10.68, 1), (3.70, -13.60, -1), (.90, -10.77, -1))
    tasks = []
    for index, (x, y, side) in enumerate(stations):
        blocks_path = index < 4
        for _ in range(40):
            home = (x + float(rng.uniform(-.055, .055)), y - float(rng.uniform(.88, 1.15)))
            goal = (x + float(rng.uniform(-.04, .04)), y + 1.12)
            bay = x + side * float(rng.uniform(.62, .82))
            parked = box_bounds((bay, y), size[1::-1])
            sweep = (min(x, bay) - .21, y - .31, max(x, bay) + .21, y + .31)
            static_margin = min(separation(sweep, wall) for wall in fixed)
            if static_margin <= .035 or not segment_clear(grid, home, goal):
                continue
            available = build_grid(training_bounds, [*fixed, parked], clearance_m=.17, resolution=.04)
            if not segment_clear(available, home, goal):
                continue
            motion = office_cart_timeline({
                "park_xy": [bay, y], "block_xy": [x, y], "body_size_xyz": size, "yaw_deg": 90,
                "enter_s": float(rng.uniform(.51, 1.47)) if blocks_path else 20.,
                "speed_mps": float(rng.uniform(.27, .43)),
                "hold_s": float(rng.uniform(1.8, 4.05)),
            })
            tasks.append({
                "id": f"OFFICE-TRAIN-LATE-{index + 1:02d}", "family": "cart",
                "start_xy": home, "start_yaw_deg": 90 + float(rng.uniform(-9, 9)),
                "goal_xy": goal, "goal_yaw_deg": 90, "reference_xy": [home, goal], "max_steps": 195,
                "obstacle": None, "cart": motion, "must_wait": blocks_path,
                "gates": {"cart": {"axis": 1, "plane": y + .46, "direction": 1, "lateral": [x - .23, x + .23]}},
                "training_static_margin_m": static_margin,
            })
            break
        else:
            raise ValueError(f"No certified route at training station {(x, y, side)}")
    report = {"status": "training_cart_curriculum", "split": "train", "seed": args.seed,
              "scene_sha256": snapshot["scene_sha256"], "training_bounds": training_bounds, "tasks": tasks}
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
