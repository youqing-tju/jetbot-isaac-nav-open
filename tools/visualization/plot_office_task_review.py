"""Render a reviewable Office partition and certify the illustrative tasks."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import tarfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.patches import Rectangle

from office_nav.fusion.scenario_geometry import build_grid, find_route, passable_sides, segment_clear


REVIEW_BOUNDS = (-4.06, -9.2, 3.4, 1.75)
LOW_BOX_BOUNDS = (0.20, -6.25, 1.62, -4.40)
ROBOT_RADIUS_M = 0.12
CLEARANCE_M = 0.17
SCENE_HASH = "b7a419d568bfd4f7889fabc6f984b53fcf0803087b5bcdff382f4df9af3ce750"


def xy_box(center, size):
    return tuple(np.r_[np.subtract(center, np.asarray(size) / 2), np.add(center, np.asarray(size) / 2)])


def rect_clearance(a, b):
    return math.hypot(max(a[0] - b[2], b[0] - a[2], 0), max(a[1] - b[3], b[1] - a[3], 0))


def length(path):
    return sum(math.dist(a, b) for a, b in zip(path, path[1:]))


def checked_path(bounds, boxes, start, goal):
    grid = build_grid(bounds, boxes, clearance_m=CLEARANCE_M, resolution=0.04)
    path = find_route(grid, start, goal)
    if path is None:
        raise ValueError(f"No route with {CLEARANCE_M} m center clearance from {start} to {goal}")
    return grid, path


def historical_paths(archive):
    with tarfile.open(archive, "r:gz") as source:
        return {
            name: np.asarray([json.loads(line)["xy"] for line in source.extractfile(f"{name}/trace.jsonl")])
            for name in ("guided", "final_only", "cart_restart_probe")
        }


def verify_long_route(boxes):
    start, goal = (-3.57, -8.50), (1.15, 0.50)
    cart_start, cart_block = (-2.82, -7.53), (-3.53, -7.53)
    cart_size = (0.42, 0.62)
    a, b = xy_box(cart_start, cart_size), xy_box(cart_block, cart_size)
    sweep = (min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3]))
    box_center, box_size = (-3.50, -4.90), (0.28, 0.28)
    low_box = xy_box(box_center, box_size)
    static_clearance = min(rect_clearance(sweep, item) for item in boxes)
    box_clearance = min(rect_clearance(low_box, item) for item in boxes)
    separation = rect_clearance(sweep, low_box)
    if min(static_clearance, box_clearance) < 0.01 or separation < 0.80:
        raise ValueError("Office cart sweep or box violates geometric clearance")
    _, reference = checked_path(REVIEW_BOUNDS, boxes, start, goal)
    _, feasible = checked_path(REVIEW_BOUNDS, [*boxes, a, low_box], start, goal)
    if not 10.0 <= length(reference) <= 18.0:
        raise ValueError("Office review route must be 10–18 m")
    return {
        "id": "OFFICE-REVIEW-WEST-NORTH",
        "start_xy": start,
        "goal_xy": goal,
        "goal_yaw_deg": 0.0,
        "static_reference_xy": reference,
        "after_cart_withdrawal_feasible_xy": feasible,
        "reference_length_m": length(reference),
        "open_route_length_m": length(feasible),
        "box": {"center": [*box_center, 0.06], "size": [*box_size, 0.12], "xy_bounds": low_box},
        "cart": {
            "park_xy": cart_start, "block_xy": cart_block, "body_size_xyz": [0.62, 0.42, 0.96],
            "yaw_deg": 90.0, "enter_s": 1.0, "speed_mps": 0.28, "hold_s": 4.5,
            "fully_withdrawn_s": 1.0 + 2 * math.dist(cart_start, cart_block) / 0.28 + 4.5,
            "swept_xy_bounds": sweep,
        },
        "min_cart_sweep_to_fixed_geometry_m": static_clearance,
        "min_box_to_fixed_geometry_m": box_clearance,
        "cart_sweep_to_box_m": separation,
    }


def verify_low_box_pair(boxes):
    start, goal = (0.86, -6.0), (0.86, -4.65)
    _, reference = checked_path(LOW_BOX_BOUNDS, boxes, start, goal)
    cases = []
    for x, expected in ((0.61, "right"), (1.08, "left")):
        obstacle = xy_box((x, -5.50), (0.33, 0.28))
        if min(rect_clearance(obstacle, item) for item in boxes) <= 0:
            raise ValueError("Low-box pair penetrates fixed geometry")
        grid, path = checked_path(LOW_BOX_BOUNDS, [*boxes, obstacle], start, goal)
        sides = passable_sides(grid, start, goal, obstacle, travel_axis=1)
        if sides != (expected,) or segment_clear(grid, start, goal):
            raise ValueError(f"Expected one feasible local side ({expected}), found {sides}")
        cases.append({
            "allowed_side": expected, "center": [x, -5.50, 0.06], "size": [0.33, 0.28, 0.12],
            "xy_bounds": obstacle, "feasible_xy": path,
        })
    return {
        "start_xy": start, "start_yaw_deg": 90, "goal_xy": goal, "goal_yaw_deg": 90,
        "static_reference_xy": reference, "local_corridor_bounds": LOW_BOX_BOUNDS,
        "variants": cases,
    }


def draw_map(metadata, image, prior, long_route, pair, output):
    for name in ("msyh.ttc", "simhei.ttf"):
        font = Path("C:/Windows/Fonts") / name
        if font.is_file():
            font_manager.fontManager.addfont(font)
            plt.rcParams["font.family"] = font_manager.FontProperties(fname=font).get_name()
            break
    plt.rcParams["axes.unicode_minus"] = False
    figure, (full, detail) = plt.subplots(1, 2, figsize=(10.7, 10), layout="constrained")
    figure.suptitle("Office randomized task regions and review examples", fontsize=16)
    figure.supxlabel("Yellow lines: original scene markers · Red lines: historical measured trajectories", fontsize=9)
    extent = metadata["extent_world_xy_m"]
    for axes in (full, detail):
        axes.imshow(image, extent=extent, alpha=0.60)
        axes.set_xlabel("World coordinate X (m)")
        axes.set_ylabel("World coordinate Y (m)")
        axes.set_aspect("equal")
    xmin, ymin, xmax, ymax = REVIEW_BOUNDS
    full.add_patch(Rectangle((xmin, ymin), xmax-xmin, ymax-ymin, color="#128075", alpha=0.18,
                             label="Holdout candidate · west aisle and north region"))
    for name, path in prior.items():
        full.plot(*path.T, color="#993d29", linewidth=1.7, alpha=0.85,
                  label="Recorded long-route measurement" if name == "guided" else None)
    full.scatter([1.11], [-10.54], marker="s", color="#993d29", s=42, label="C1 and low-box development region")
    full.set_title("Office orthographic view")
    full.legend(loc="lower left", fontsize=9)
    detail.set(xlim=(xmin-0.18, xmax+0.20), ylim=(ymin-0.22, ymax+0.18),
               title=f"Long task example · static reference {long_route['reference_length_m']:.2f} m")
    detail.plot(*np.asarray(long_route["static_reference_xy"]).T, color="#075892", lw=2.4,
                label="Static map reference route")
    detail.plot(*np.asarray(long_route["after_cart_withdrawal_feasible_xy"]).T, color="#0b6b52",
                lw=1.5, ls="--", label="Geometrically reachable route after cart clears")
    for item, color, label in (
        (long_route["cart"]["swept_xy_bounds"], "#ae4b00", "Cart swept area"),
        (long_route["box"]["xy_bounds"], "#9c1950", "Low box"),
        (pair["local_corridor_bounds"], "#613a99", "Paired low-box local corridor"),
    ):
        a, b, c, d = item
        detail.add_patch(Rectangle((a,b), c-a, d-b, facecolor=color, edgecolor=color,
                                   alpha=0.60, label=label))
    for point, label in ((long_route["start_xy"], "Start"), (long_route["goal_xy"], "Goal")):
        detail.scatter(*point, s=33, color="#132537")
        detail.annotate(label, xy=point, xytext=(8, 5), textcoords="offset points")
    detail.legend(loc="lower right", fontsize=9)
    figure.savefig(output, dpi=170)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--history", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    collider_path = args.inputs / "office_colliders.json"
    collider_data = json.loads(collider_path.read_text(encoding="utf-8"))
    metadata = json.loads((args.inputs / "office_orthographic.json").read_text(encoding="utf-8"))
    if collider_data["scene_sha256"] != SCENE_HASH or metadata["source_sha256"] != SCENE_HASH:
        raise ValueError("Office collider and orthographic revisions differ")
    boxes = [(*item["min"][:2], *item["max"][:2]) for item in collider_data["objects"]
             if not item["prim"].startswith("/World/StaticObstacles/")]
    prior = historical_paths(args.history)
    xmin, ymin, xmax, ymax = REVIEW_BOUNDS
    inside = lambda points: ((points[:,0] >= xmin) & (points[:,0] <= xmax)
                            & (points[:,1] >= ymin) & (points[:,1] <= ymax))
    if any(inside(path).any() for path in prior.values()):
        raise ValueError("Previously measured long route enters the proposed holdout")
    long_route = verify_long_route(boxes)
    pair = verify_low_box_pair(boxes)
    args.out.mkdir(parents=True, exist_ok=True)
    report = {
        "status": "geometric_review_examples",
        "scene_sha256": SCENE_HASH,
        "colliders_sha256": hashlib.sha256(collider_path.read_bytes()).hexdigest(),
        "input_collider_count": len(collider_data["objects"]),
        "fixed_collider_count": len(boxes),
        "assumed_robot_radius_m": ROBOT_RADIUS_M,
        "center_clearance_required_m": CLEARANCE_M,
        "holdout_candidate_bounds": REVIEW_BOUNDS,
        "known_long_route_samples_inside_holdout": {name: int(inside(path).sum()) for name, path in prior.items()},
        "long_route": long_route,
        "box_pair": pair,
    }
    (args.out / "office_review_examples.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    draw_map(metadata, plt.imread(args.inputs / "office_orthographic.png"), prior, long_route,
             pair, args.out / "office_route_partition.png")
    print(f"Office reference {long_route['reference_length_m']:.2f} m, "
          f"cart-box gap {long_route['cart_sweep_to_box_m']:.2f} m, low-box sides verified")


if __name__ == "__main__":
    main()
