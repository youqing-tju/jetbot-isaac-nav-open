"""Matched low-box placements with the same static route and opposite short detours."""

from __future__ import annotations

import argparse
from collections import Counter
import math
from pathlib import Path

import numpy as np

from .randomized_tasks import BOUNDS, CLEARANCE, LAYOUTS, SCHEMA, _clear_rect, _rect, write_bank
from .scenario_geometry import build_grid, segment_clear


RESOLUTION_M = .08
COLLISION_RADIUS_M = .12


def _make_pair(grid, walls, layout, pair_id, rng, *, diagnostic):
    cells = np.argwhere(~grid.occ)
    row, col = cells[rng.integers(len(cells))]
    encounter = np.asarray(grid.cell_to_world(int(col), int(row)))
    axis = int(rng.integers(2))
    forward = np.zeros(2)
    forward[axis] = rng.choice((-1., 1.))
    left = np.asarray((-forward[1], forward[0]))
    approach_m, exit_m = rng.uniform(1.60, 2.12), rng.uniform(1.18, 1.76)
    start, goal = encounter - approach_m * forward, encounter + exit_m * forward
    if not segment_clear(grid, start, goal):
        return [], "static_route"

    decision = encounter - rng.uniform(1.10, 1.26) * forward
    size = np.zeros(3)
    size[axis] = rng.uniform(.24, .39)
    size[1 - axis] = rng.uniform(.34, .41)
    size[2] = rng.uniform(.09, .148)
    shoulder = size[axis] / 2 + .37
    offset = rng.uniform(.185, .224)
    offsets = (offset, offset - rng.uniform(.018, .036))
    detour = rng.uniform(.33, .43)
    nominal_yaw = math.degrees(math.atan2(forward[1], forward[0]))
    reference = [start.tolist(), goal.tolist()]
    common = {
        "pair_id": pair_id, "layout_id": layout, "start_xy": reference[0], "goal_xy": reference[-1],
        "start_yaw_deg": nominal_yaw + float(rng.uniform(-13., 13.)),
        "goal_yaw_deg": nominal_yaw + float(rng.uniform(-28., 28.)),
        "reference_xy": reference, "reference_length_m": approach_m + exit_m,
        "max_steps": math.ceil(10 * ((approach_m + exit_m) / .095 + 24)),
        "sample_weight": 1., "cart": None, "cart_box_separation_m": None,
        "decision_xy": decision.tolist(), "encounter_xy": encounter.tolist(),
        "forward_unit_xy": forward.tolist(), "left_unit_xy": left.tolist(),
    }
    variants = []
    for side, name in ((1, "left"), (-1, "right")):
        entry = encounter - shoulder * forward + side * detour * left
        departure = encounter + shoulder * forward + side * detour * left
        path = [point.tolist() for point in (start, decision, entry, departure, goal)]
        for variant, lateral_offset in enumerate(offsets[:1] if diagnostic else offsets):
            center = encounter - side * lateral_offset * left
            rect = _rect(center, size)
            if not _clear_rect(rect, walls):
                return [], "box_overlaps_wall"
            # Both placements intersect the swept footprint on the straight route.
            if lateral_offset >= size[1 - axis] / 2 + COLLISION_RADIUS_M:
                return [], "straight_does_not_hit_box"
            grid_with_box = build_grid(BOUNDS, [*walls, rect], clearance_m=CLEARANCE, resolution=RESOLUTION_M)
            if not all(segment_clear(grid_with_box, a, b) for a, b in zip(path, path[1:])):
                return [], "detour_clearance"
            variants.append({
                **common, "id": f"{pair_id}-{name}-{variant}", "pass_side": side, "variant": variant,
                "family": "box", "route_family": f"{layout}/box", "open_route_xy": path,
                "obstacle": {"kind": "box", "center": [*center.tolist(), size[2] / 2], "size": size.tolist()},
            })

    if diagnostic:
        variants.append({
            **common, "id": f"{pair_id}-empty-0", "pass_side": 0, "variant": 0,
            "family": "route", "route_family": f"{layout}/route", "obstacle": None,
            "open_route_xy": reference,
        })
    return variants, None


def generate_box_pair_bank(split, *, seed, per_layout):
    if split not in ("train", "validation") or per_layout < 1:
        raise ValueError("Box pairs require a train or validation split and a positive count")

    rng = np.random.default_rng(seed)
    layouts = LAYOUTS[split]
    rejected = Counter()
    tasks = []
    for layout, walls in layouts.items():
        grid = build_grid(BOUNDS, walls, clearance_m=CLEARANCE, resolution=RESOLUTION_M)
        seen = set()
        for _ in range(2000 + 120 * per_layout):
            number = len(seen)
            if number >= per_layout:
                break
            pair_id = f"{split}-box-pair-{layout}-{number:03d}"
            row_seed = int(rng.integers(2**63))
            rows, reason = _make_pair(grid, walls, layout, pair_id, np.random.default_rng(row_seed),
                                      diagnostic=split == "validation")
            if not rows:
                rejected[reason] += 1
                continue
            poses = tuple(sorted((tuple(rows[0]["start_xy"]), tuple(rows[0]["goal_xy"]))))
            if poses in seen:
                rejected["duplicate_route"] += 1
                continue
            seen.add(poses)
            tasks.extend(dict(row, seed=row_seed) for row in rows)
        if len(seen) != per_layout:
            raise RuntimeError(f"Generated {len(seen)}/{per_layout} pairs for {layout}: {dict(rejected)}")
    return {
        "schema": SCHEMA, "split": split, "seed": seed, "pairs_per_layout": per_layout,
        "layouts": {name: {"bounds": list(BOUNDS), "boxes": [list(box) for box in walls]}
                    for name, walls in layouts.items()},
        "tasks": tasks, "rejected": dict(rejected),
    }


def local_pair_xy(task, xy):
    """Return signed forward/left distance from the static route encounter point."""
    delta = np.asarray(xy) - task["encounter_xy"]
    return float(delta @ task["forward_unit_xy"]), float(delta @ task["left_unit_xy"])


def pick_replay_arms(episodes, *, per_layout, phase_counts):
    """Select complete groups with the same layouts, phases and side totals in both arms."""
    if per_layout < 2 or per_layout % 2:
        raise ValueError("Replay arms require a positive, even number of pairs per layout")
    grouped = {}
    for episode in episodes:
        grouped.setdefault(episode["layout_id"], {}).setdefault(episode["pair_id"], []).append(episode)
    arms = {"same-side": [], "swap-side": []}
    for layout, groups in sorted(grouped.items()):
        admissible = []
        for _, group in sorted(groups.items()):
            good = {(row["pass_side"], row["variant"]): row for row in group
                    if row["accepted"] and all(len(row["phase_ticks"].get(phase, [])) >= count
                                              for phase, count in phase_counts.items())}
            if len(group) == 4 and good.keys() == {(side, variant) for side in (-1, 1) for variant in (0, 1)}:
                admissible.append(good)
        if len(admissible) < per_layout:
            raise ValueError(f"{layout} has {len(admissible)} complete pairs, need {per_layout}")
        for index, group in enumerate(admissible[:per_layout]):
            side = 1 if index % 2 == 0 else -1
            arms["same-side"].extend((group[side, 0], group[side, 1]))
            arms["swap-side"].extend((group[side, 0], group[-side, 1]))
    return arms


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("train", "validation"), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--per-layout", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    write_bank(args.out, generate_box_pair_bank(args.split, seed=args.seed, per_layout=args.per_layout))


if __name__ == "__main__":
    main()
