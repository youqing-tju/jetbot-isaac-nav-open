"""Build matched training and development banks for the stop and wait experiments."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np

from .contract import ActionContract, SuccessConfig
from .randomized_tasks import check_split_isolation, read_bank, write_bank
from .scenario_geometry import build_grid, segment_clear
from .waiting_tasks import add_waiting_tasks


STOP_BANDS = (
    ("in_pose", .006, .028, 1.5),
    ("near", .04, .12, 12.),
    ("approach", .12, .40, 28.),
)


def near_stop_bank(bank, *, seed, per_band):
    if bank["split"] not in ("train", "validation") or per_band < 1:
        raise ValueError("Use a development bank and a positive number of episodes")
    stops = [task for task in bank["tasks"] if task["family"] == "stop"]
    layouts = {name: layout for name, layout in bank["layouts"].items()
               if any(task["layout_id"] == name for task in stops)}
    if not layouts or per_band < len(layouts):
        raise ValueError("Each stop band needs at least one episode per available layout")
    grids = {name: build_grid(layout["bounds"], layout["boxes"], clearance_m=.17)
             for name, layout in layouts.items()}
    rng = np.random.default_rng(seed)
    rows = []
    for band, low, high, yaw_range in STOP_BANDS:
        templates = {name: [task for task in stops if task["layout_id"] == name
                            and math.dist(task["reference_xy"][-2], task["goal_xy"]) >= high]
                     for name in layouts}
        for index in range(per_band):
            name = list(layouts)[index % len(layouts)]
            if not templates[name]:
                raise ValueError(f"No source approaches in {name} reach {high} m")
            for _ in range(64):
                task = templates[name][int(rng.integers(len(templates[name])))]
                goal = np.asarray(task["goal_xy"])
                backwards = np.asarray(task["reference_xy"][-2]) - goal
                distance = float(rng.uniform(low, high))
                start = (goal + backwards * (distance / np.linalg.norm(backwards))).tolist()
                if not segment_clear(grids[name], start, goal):
                    continue
                rows.append({
                    **task,
                    "id": f'{bank["split"]}-recovery-stop-{band}-{index + 1:03d}',
                    "seed": int(rng.integers(2**63)),
                    "source_task_id": task["id"],
                    "recovery_band": band,
                    "start_xy": start,
                    "start_yaw_deg": task["goal_yaw_deg"] + float(rng.uniform(-yaw_range, yaw_range)),
                    "reference_xy": [start, task["goal_xy"]],
                    "reference_length_m": distance,
                    "max_steps": 160,
                    "sample_weight": 1.,
                })
                break
            else:
                raise ValueError(f"Could not find a clear near-goal start in {name}")
    return {**bank, "layouts": layouts, "tasks": rows}


def stationary_heading_bank(bank, *, seed, per_layout):
    """Sample still starts inside the position limit with signed heading errors."""
    if bank["split"] != "train" or per_layout < 2 or per_layout % 2:
        raise ValueError("Use a training bank and an even count per layout")
    rng = np.random.default_rng(seed)
    rows = []
    for name, layout in bank["layouts"].items():
        templates = [task for task in bank["tasks"] if task["layout_id"] == name and task["family"] == "stop"]
        if not templates:
            raise ValueError(f"No stop goal in {name}")
        grid = build_grid(layout["bounds"], layout["boxes"], clearance_m=.17)
        for index in range(per_layout):
            for _ in range(64):
                task = templates[int(rng.integers(len(templates)))]
                goal = task["goal_xy"]
                distance, bearing = float(rng.uniform(.014, .029)), float(rng.uniform(-math.pi, math.pi))
                start = [goal[0] + distance * math.cos(bearing), goal[1] + distance * math.sin(bearing)]
                if segment_clear(grid, start, goal):
                    break
            else:
                raise RuntimeError(f"Could not sample a clear heading-correction start for {name}")
            error = float(rng.uniform(2.5, 12.)) * (-1 if index % 2 else 1)
            rows.append({
                **task, "id": f"train-stationary-heading-{len(rows) + 1:04d}",
                "source_task_id": task["id"], "seed": int(rng.integers(2**63)),
                "recovery_band": "stationary_heading", "start_xy": start,
                "start_yaw_deg": task["goal_yaw_deg"] - error,
                "reference_xy": [start, goal], "open_route_xy": [start, goal], "reference_length_m": distance,
                "max_steps": 160, "sample_weight": 1.,
            })
    return {**bank, "tasks": rows, "stationary_heading_seed": seed}


def _sampling_group(task):
    if task.get("requires_clearance_window"):
        return "wait"
    if task["family"] == "stop":
        return "stop"
    return "other"


def reweight_waiting(bank, *, fraction):
    if bank["split"] != "train" or not 0 < fraction < 1:
        raise ValueError("Waiting weights require a training bank and a fraction in (0, 1)")
    groups = {"wait": 0., "stop": 0., "other": 0.}
    for task in bank["tasks"]:
        groups[_sampling_group(task)] += task["sample_weight"]
    total = sum(groups.values())
    other = total * (1. - fraction) - groups["stop"]
    if min(groups.values()) <= 0 or other <= 0:
        raise ValueError("Keep a positive weight for waiting, stopping and the other families")
    scales = {"stop": 1., "wait": total * fraction / groups["wait"], "other": other / groups["other"]}
    return {
        **bank, "requested_waiting_fraction": fraction,
        "tasks": [dict(task, sample_weight=task["sample_weight"] * scales[_sampling_group(task)])
                  for task in bank["tasks"]],
    }


def with_later_cart_entries(bank, *, seed):
    """Put some approaching robots and entering carts into the aisle together."""
    if bank["split"] != "train":
        raise ValueError("Only training cart schedules can be resampled")
    rng = np.random.default_rng(seed)
    speed_limit = ActionContract().wheel_radius_m * ActionContract().max_wheel_rad_s
    rows = []
    waiting_count = 0
    for original in bank["tasks"]:
        task = original
        if task.get("requires_clearance_window"):
            waiting_count += 1
            if waiting_count % 2 == 0:
                cart = task["cart"]
                distance_to_far_edge = abs(cart["block_xy"][0] - task["start_xy"][0]) + cart["size"][0] / 2
                remaining = distance_to_far_edge / speed_limit - cart["block_s"] - .25
                delay = min(float(rng.uniform(.8, 1.5)), max(0., remaining))
                times = {key: cart[key] + delay for key in ("enter_s", "block_s", "leave_s", "clear_s")}
                task = {**task, "cart": {**cart, **times}, "added_cart_entry_delay_s": delay}
        rows.append(task)
    return {**bank, "later_arrival_seed": seed, "tasks": rows}


def waiting_development_bank(base, *, seed, count):
    if base["split"] != "validation":
        raise ValueError("The waiting development suite requires the validation split")
    extended = add_waiting_tasks(base, seed=seed, count=count)
    waiting = [task for task in extended["tasks"] if task.get("requires_clearance_window")]
    rows = []
    for task in waiting:
        cart = task["cart"]
        parked = {**cart, "block_xy": cart["park_xy"], "exit_xy": cart["park_xy"],
                  "enter_s": 0., "block_s": 0., "leave_s": 0., "clear_s": 0.}
        direction = math.copysign(1., task["goal_xy"][0] - task["start_xy"][0])
        plane = cart["block_xy"][0] + direction * (cart["size"][0] / 2 + .12)
        moving = {**task, "max_steps": 360, "recovery_wait": "wait", "recovery_gate_x": plane}
        clear = {**moving, "id": task["id"].replace("-wait-", "-clear-"), "cart": parked,
                 "requires_clearance_window": False, "recovery_wait": "clear"}
        rows.extend((moving, clear))
    names = {task["layout_id"] for task in rows}
    return {**extended, "layouts": {name: extended["layouts"][name] for name in names}, "tasks": rows}


def track_development_step(task, info, evidence, *, step_s):
    elapsed = int(info["steps"]) * step_s
    if task.get("family") == "box" and not bool(info["collision"]):
        evidence["min_goal_distance_m"] = min(
            evidence.get("min_goal_distance_m", float("inf")), float(info["position_error_m"])
        )
    if "recovery_band" in task:
        limits = SuccessConfig()
        evidence["peak_hold_s"] = max(evidence.get("peak_hold_s", 0.), float(info["hold_s"]))
        if (float(info["position_error_m"]) <= limits.position_m
                and abs(float(info["heading_error_rad"])) <= math.radians(limits.yaw_deg)):
            evidence.setdefault("first_pose_s", elapsed)
    if "recovery_wait" in task and not bool(info["collision"]):
        direction = math.copysign(1., task["goal_xy"][0] - task["start_xy"][0])
        if (float(info["x_m"]) - task["recovery_gate_x"]) * direction >= 0:
            evidence.setdefault("cart_pass_s", elapsed)
        if elapsed < task["cart"]["clear_s"] and bool(info["stopped"]):
            evidence["stopped_before_clear_s"] = evidence.get("stopped_before_clear_s", 0.) + step_s


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--waiting-train", type=Path, required=True)
    parser.add_argument("--base-validation", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    base_train = read_bank(args.waiting_train, expected_split="train")
    base_validation = read_bank(args.base_validation, expected_split="validation")
    stop_train = near_stop_bank(base_train, seed=1351, per_band=54)
    stop_val = near_stop_bank(base_validation, seed=1352, per_band=8)
    timing = with_later_cart_entries(base_train, seed=1353)
    wait_low = reweight_waiting(timing, fraction=.05)
    wait_high = reweight_waiting(timing, fraction=.25)
    wait_val = waiting_development_bank(base_validation, seed=1354, count=12)
    check_split_isolation(stop_train, stop_val)
    check_split_isolation(wait_low, wait_val)
    for name, suite in (("stop-train", stop_train), ("stop-val", stop_val), ("wait-05", wait_low),
                        ("wait-25", wait_high), ("wait-val", wait_val)):
        path = args.out / f"{name}.json"
        write_bank(path, suite)
        print(f"{path}: {len(suite['tasks'])} episodes")


if __name__ == "__main__":
    main()
