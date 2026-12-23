"""Freeze geometrically checked Office episodes without loading a policy."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from office_nav.fusion.office_scenarios import office_cart_timeline
from office_nav.fusion.scenario_geometry import build_grid, find_route, passable_sides, segment_clear


def box_bounds(center, size):
    xy = np.asarray(center)[:2]
    half = np.asarray(size)[:2] / 2
    return [*(xy - half).tolist(), *(xy + half).tolist()]


def separation(a, b):
    return math.hypot(max(a[0] - b[2], b[0] - a[2], 0), max(a[1] - b[3], b[1] - a[3], 0))


def _length(path):
    return sum(math.dist(a,b) for a,b in zip(path,path[1:]))


def _gate(plane, band):
    return {"axis": 1, "plane": plane, "direction": 1, "lateral": list(band)}


def _common(task_id, family, start, goal, reference, rng):
    a, b = reference[:2]
    heading = math.degrees(math.atan2(b[1]-a[1], b[0]-a[0]))
    return {
        "id": task_id, "family": family, "start_xy": list(start), "goal_xy": list(goal),
        "start_yaw_deg": heading + rng.uniform(-15, 15), "goal_yaw_deg": rng.uniform(-110, 110),
        "reference_xy": reference, "max_steps": min(2400, math.ceil(10 * (_length(reference) / .08 + 26))),
    }


def generate_office_test(review, colliders, *, seed):
    """Six cases per family, with matched left/right/empty low-box cases."""
    if review["scene_sha256"] != colliders["scene_sha256"]:
        raise ValueError("Office review and collider snapshots do not match")
    rng = np.random.default_rng(seed)
    fixed = [(*item["min"][:2], *item["max"][:2]) for item in colliders["objects"]
             if not item["prim"].startswith("/World/StaticObstacles/")]
    bounds = review["holdout_candidate_bounds"]
    margin = review["center_clearance_required_m"]
    radius = review["assumed_robot_radius_m"]
    grid = build_grid(bounds, fixed, clearance_m=margin, resolution=.04)
    pair = review["box_pair"]
    pair_bounds = pair["local_corridor_bounds"]
    pair_grid = build_grid(pair_bounds, fixed, clearance_m=margin, resolution=.04)
    cases, rejected = [], Counter()

    def length_ok(route, minimum, maximum):
        return route is not None and minimum <= _length(route) <= maximum

    for family in ("stop", "box", "cart", "combined", "route"):
        accepted = 0
        for _ in range(800):
            identifier = f"OFFICE-TEST-{family.upper()}-{accepted + 1:02d}"
            if family == "stop":
                goal = (rng.uniform(-.10, 1.96), rng.uniform(.49, .79))
                start = (goal[0] - rng.uniform(.42, 1.16), rng.uniform(.49, .79))
                reference = find_route(grid, start, goal)
                if not length_ok(reference, .40, 1.6):
                    rejected["terminal_connectivity"] += 1
                    continue
                cases.append({**_common(identifier, family, start, goal, reference, rng),
                              "cart": None, "obstacle": None, "gates": {}})
                accepted += 1
            elif family == "box":
                start = (rng.uniform(.81, .91), rng.uniform(-6.03, -5.89))
                goal = (rng.uniform(.81, .92), rng.uniform(-4.77, -4.62))
                reference = find_route(pair_grid, start, goal)
                if reference is None:
                    rejected["pair_start_goal"] += 1
                    continue
                y, height = rng.uniform(-5.52, -5.23), rng.uniform(.09, .15)
                width, depth = rng.uniform(.31, .35), rng.uniform(.25, .29)
                common = _common(identifier, family, start, goal, reference, rng)
                variants = []
                for side, x in (("right", rng.uniform(.58,.65)), ("left", rng.uniform(1.05,1.12))):
                    center, size = [x,y,height/2], [width,depth,height]
                    obstacle = box_bounds(center, size)
                    if min(separation(obstacle, rect) for rect in fixed) < .01:
                        break
                    blocked = build_grid(pair_bounds, [*fixed, obstacle], clearance_m=margin, resolution=.04)
                    if passable_sides(blocked, start, goal, obstacle, travel_axis=1) != (side,):
                        break
                    if segment_clear(blocked, start, goal):
                        break
                    variants.append({
                        **common, "id": f"{identifier}-{side.upper()}", "expected_side": side, "cart": None,
                        "obstacle": {"center": center, "size": size},
                        "gates": {"box": _gate(obstacle[3] + radius, pair_bounds[::2])},
                    })
                if len(variants) != 2:
                    rejected["pair_feasibility"] += 1
                    continue
                cases.extend([*variants, {**common, "id": f"{identifier}-EMPTY",
                                          "cart": None, "obstacle": None, "gates": {}}])
                accepted += 3
            else:
                start = (rng.uniform(-3.60, -3.47), rng.uniform(-8.85, -8.38))
                if family == "cart":
                    goal = (rng.uniform(-3.55, -3.35), rng.uniform(-6.68, -6.12))
                    lengths = (1.45, 3.05)
                elif family == "combined":
                    goal = (rng.uniform(-3.50, -2.97), rng.uniform(-4.16, -3.44))
                    lengths = (4.0, 5.8)
                else:
                    goal = (rng.uniform(-.33, 2.65), rng.uniform(.49, .80))
                    lengths = (10.0, 18.0)
                reference = find_route(grid, start, goal)
                if not length_ok(reference, *lengths):
                    rejected["route_length_or_connectivity"] += 1
                    continue
                y = rng.uniform(-7.59, -7.48)
                park, block = [rng.uniform(-2.86,-2.78), y], [rng.uniform(-3.57,-3.48), y]
                body = [.62,.42,.96]
                parked = box_bounds(park, [body[1],body[0]])
                blocking = box_bounds(block, [body[1],body[0]])
                sweep = [blocking[0], blocking[1], parked[2], parked[3]]
                if min(separation(sweep, rect) for rect in fixed) < .02:
                    rejected["cart_sweep"] += 1
                    continue
                cart = office_cart_timeline({
                    "park_xy": park, "block_xy": block, "body_size_xyz": body, "yaw_deg": 90,
                    "enter_s": rng.uniform(.3,2.5), "speed_mps": rng.uniform(.24,.37),
                    "hold_s": rng.uniform(1.0,6.6),
                })
                box = None
                extra = [parked]
                gates = {"cart": _gate(sweep[3] + radius, (-3.9,-2.52))}
                clearance = None
                if family != "cart":
                    height = rng.uniform(.09,.15)
                    center = [rng.uniform(-3.54,-3.46), rng.uniform(-5.16,-4.65), height/2]
                    size = [rng.uniform(.25,.31), rng.uniform(.25,.31), height]
                    obstacle = box_bounds(center, size)
                    clearance = separation(obstacle, sweep)
                    if clearance < .8 or min(separation(obstacle, rect) for rect in fixed) < .025:
                        rejected["combined_geometry"] += 1
                        continue
                    box = {"center": center, "size": size}
                    extra.append(obstacle)
                    gates["box"] = _gate(obstacle[3] + radius, (-3.9,-2.52))
                open_grid = build_grid(bounds, [*fixed, *extra], clearance_m=margin, resolution=.04)
                passage = find_route(open_grid, start, goal)
                if passage is None:
                    rejected["passage_after_cart"] += 1
                    continue
                cases.append({
                    **_common(identifier,family,start,goal,reference,rng),
                    "cart": cart, "cart_swept_xy_bounds": sweep, "cart_box_separation_m": clearance,
                    "obstacle": box, "gates": gates, "feasible_xy": passage,
                    "reference_length_m": _length(reference),
                })
                accepted += 1
            if accepted == 6:
                break
        else:
            raise RuntimeError(f"Office geometry furnished {accepted}/6 {family} tasks")
    return {
        "schema": "jetbot-office-randomized-v1", "status": "frozen_geometry_verified", "split": "test",
        "scene_sha256": review["scene_sha256"], "seed": seed, "holdout_bounds": bounds,
        "rejected": dict(rejected), "tasks": cases,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--review", type=Path, required=True)
    parser.add_argument("--colliders", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", default=202612052, type=int)
    args = parser.parse_args()
    review = json.loads(args.review.read_text(encoding="utf-8"))
    colliders = json.loads(args.colliders.read_text(encoding="utf-8"))
    result = generate_office_test(review, colliders, seed=args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as target:
        target.write(json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n")
    print(Counter(task["family"] for task in result["tasks"]))
    print(hashlib.sha256(args.out.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
