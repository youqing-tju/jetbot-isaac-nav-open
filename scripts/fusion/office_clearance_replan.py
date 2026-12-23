"""Increase fixed-map clearance on the turning portion of an Office route."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from office_nav.fusion.office_scenarios import review_tasks
from office_nav.fusion.scenario_geometry import build_grid, find_route, segment_clear


def replan(reference, bounds, fixed):
    points = np.asarray(reference, dtype=float)
    delta = np.diff(points, axis=0)
    lengths = np.linalg.norm(delta, axis=1)
    directions = delta / lengths[:, None]
    turns = np.flatnonzero((directions[:-1] * directions[1:]).sum(axis=1) < math.cos(math.pi / 8))
    if len(turns) == 0:
        return reference, None
    first = turns[0]
    cut = points[first] + directions[first] * max(0., lengths[first] - 1.)
    for margin in (.26, .24, .22, .20):
        grid = build_grid(bounds, fixed, clearance_m=margin, resolution=.04)
        suffix = find_route(grid, cut, points[-1])
        if suffix is not None and all(segment_clear(grid, a, b) for a, b in zip(suffix, suffix[1:])):
            prefix = [p.tolist() for p in points[:first + 1]]
            if math.dist(prefix[-1], suffix[0]) < 1e-9:
                prefix.pop()
            return prefix + [[float(x), float(y)] for x, y in suffix], margin
    return reference, None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", type=Path, required=True)
    parser.add_argument("--colliders", type=Path, required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = json.loads(args.suite.read_text(encoding="utf-8"))
    snapshot = json.loads(args.colliders.read_text(encoding="utf-8"))
    if report["scene_sha256"] != snapshot["scene_sha256"]:
        raise ValueError("Fixed geometry is from a different Office USD")
    if report["status"] == "geometric_review_examples":
        tasks = review_tasks(report)
        bounds = report["holdout_candidate_bounds"]
    else:
        tasks = report["tasks"]
        bounds = report["holdout_bounds"]
    task, = [task for task in tasks if task["id"] == args.task]
    fixed = [(*obj["min"][:2], *obj["max"][:2]) for obj in snapshot["objects"]
             if not obj["prim"].startswith("/World/StaticObstacles/")]
    original = task["reference_xy"]
    revised, margin = replan(original, bounds, fixed)
    length = sum(math.dist(a, b) for a, b in zip(revised, revised[1:]))
    if not (10 <= length <= 18):
        raise ValueError("The Office challenge requires a long route of 10 to 18 meters")
    task = {**task, "reference_xy": revised}
    output = {
        "status": "fixed_map_replanned_route", "scene_sha256": snapshot["scene_sha256"],
        "original_suite_sha256": hashlib.sha256(args.suite.read_bytes()).hexdigest(),
        "reference_length_m": length, "suffix_clearance_m": margin,
        "previous_reference_xy": original, "tasks": [task],
    }
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(output, stream, indent=2)
        stream.write("\n")
    print(json.dumps({"task": task["id"], "length_m": length, "suffix_clearance_m": margin, "guide": revised}))


if __name__ == "__main__":
    main()
