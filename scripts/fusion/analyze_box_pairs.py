"""Evaluate depth-only interventions, maneuver examples and closed-loop box pairs."""

from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path
from statistics import median

import numpy as np


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def numeric(values):
    return [float(value) for value in values]


def train_stats(root):
    rows = []
    for part in (0, 1):
        report = read(root / f"capture-{part}" / "result.json")
        rows.extend(report["episodes"])
    turns = [row["first_correct_turn"]["clearance_m"] for row in rows if row["accepted"]]
    vision = [row["first_seen"]["clearance_m"] for row in rows if row["accepted"]]
    steering = [abs(row["first_correct_turn"]["angular_rad_s"]) for row in rows if row["accepted"]]
    return {
        "attempted": len(rows), "accepted": len(vision), "strict_stop_success": sum(row["success"] for row in rows),
        "first_vision_m_min_median_max": [min(vision), median(vision), max(vision)],
        "first_turn_m_min_median_max": [min(turns), median(turns), max(turns)],
        "median_init_turn_rad_s": median(steering),
        "zero_lidar_hits_at_onset": sum(row["first_seen"]["lidar_box_rays"] == 0 for row in rows if row["accepted"]),
        "base_pairs": len({row["pair_id"] for row in rows}),
        "arms": read(root / "pair-replays" / "arm-selection.json"),
    }


def hold_layout_readout(features, layouts):
    """Scale on one layout and decode the safe side on the other."""
    x = features[:, :2] - features[:, 2:3]
    x = x.reshape(-1, x.shape[-1]).astype(np.float64)
    target = np.tile((1., -1.), len(features))
    groups = np.repeat(layouts, 2)
    reports = {}
    for test_layout in np.unique(groups):
        train = groups != test_layout
        if not train.any():
            continue
        center = x[train].mean(0)
        scale = x[train].std(0)
        cols = scale > 1e-7
        z = (x[:, cols] - center[cols]) / scale[cols]
        z_fit = z[train]
        gram = z_fit @ z_fit.T + np.eye(train.sum())
        weights = z_fit.T @ np.linalg.solve(gram, target[train])
        scores = z[~train] @ weights
        row_correct = np.sign(scores) == target[~train]
        reports[test_layout] = {"rows": int(len(scores)), "correct": int(row_correct.sum()),
                                "pair_order_correct": int((scores.reshape(-1, 2)[:, 0]
                                                           > scores.reshape(-1, 2)[:, 1]).sum())}
    return reports


def observations(folder):
    report = read(folder / "result.json")
    rows = report["observations"]
    if not rows:
        raise RuntimeError("No position-aligned left/right/empty snapshots")
    by_pair = Counter(row["pair_id"] for row in rows)
    layouts = np.asarray([row["layout_id"] for row in rows])
    with np.load(folder / "paired-observations.npz", allow_pickle=False) as bank:
        raw = np.stack([bank[row["sample"] + "_depth_small"] for row in rows])
        encoded = np.stack([bank[row["sample"] + "_features"] for row in rows])
    by_policy = {}
    for checkpoint in report["models"]:
        by_policy[checkpoint] = {}
        for split_name, selected in (
            ("all", rows),
            ("at_least_1m", [row for row in rows if min(row["clearance_m"]) >= 1.0]),
        ):
            if not selected:
                continue
            omega = np.asarray([row["actions"][checkpoint]["angular_rad_s"] for row in selected])
            linear = np.asarray([row["actions"][checkpoint]["linear_mps"] for row in selected])
            swap = omega[:, 0] - omega[:, 1]
            left, right = omega[:, 0] - omega[:, 2], omega[:, 2] - omega[:, 1]
            by_policy[checkpoint][split_name] = {
                "snapshots": len(selected), "median_yaw_left_right_empty_rad_s": numeric(np.median(omega, axis=0)),
                "median_linear_left_right_empty_mps": numeric(np.median(linear, axis=0)),
                "median_signed_yaw_swap_rad_s": float(np.median(swap)),
                "both_box_turns_correct_relative_to_empty": int(((left > .05) & (right > .05)).sum()),
                "yaw_swap_correct_order": int((swap > 0).sum()),
            }
    return {
        "snapshots": len(rows), "pair_count": len(by_pair), "layout_counts": dict(Counter(layouts.tolist())),
        "max_pose_drift_m": max(row["pose_drift_m"] for row in rows),
        "max_yaw_drift_deg": max(row["yaw_drift_deg"] for row in rows),
        "raw_depth_readout": hold_layout_readout(raw, layouts),
        "frozen_sensor_readout": hold_layout_readout(encoded, layouts),
        "policies": by_policy, "models": report["models"],
    }


def first_near_goal_ticks(trace, tasks):
    times = {}
    for row in trace:
        task = tasks[row["id"]]
        if math.dist(row["xy"], task["goal_xy"]) <= .30:
            times.setdefault(row["id"], row["tick"] / 10.)
    return times


def closed_loops(root, diagnostic="diagnostic"):
    tasks = {task["id"]: task for task in read(root / "banks" / "paired-val.json")["tasks"]}
    summaries = {}
    for folder in sorted((root / diagnostic).iterdir()):
        if not folder.is_dir() or folder.name == "observations":
            continue
        report = read(folder / "result.json")
        rows = report["episodes"]
        box = [row for row in rows if row["pass_side"]]
        empty = [row for row in rows if not row["pass_side"]]
        passed = Counter(row["pair_id"] for row in box if row["safe_arrival"] and row["correct_side"])
        physical_collision = Counter(source for row in box for source in row.get("collision_sources", []))
        turns = [row["first_correct_turn"]["clearance_m"] for row in box if row["first_correct_turn"]]
        with (folder / "trace.jsonl").open(encoding="utf-8") as lines:
            near_times = first_near_goal_ticks((json.loads(line) for line in lines), tasks)
        empty_times = [near_times[row["task_id"]] for row in empty
                       if row["safe_arrival"] and row["task_id"] in near_times]
        summaries[folder.name] = {
            "checkpoint": report["models"], "box_cases": len(box), "empty_cases": len(empty),
            "box_safe_arrival": sum(row["safe_arrival"] for row in box),
            "box_arrival_on_expected_side": sum(passed.values()),
            "both_sides_safe": sum(total == 2 for total in passed.values()),
            "total_pairs": len({row["pair_id"] for row in box}), "collision": sum(row["collision"] for row in box),
            "collision_sources": dict(physical_collision), "correct_turn_observations": len(turns),
            "median_first_correct_turn_clearance_m": median(turns) if turns else None,
            "median_min_box_clearance_m": median(row["min_box_clearance_m"] for row in box),
            "empty_arrival": sum(row["safe_arrival"] for row in empty),
            "empty_median_time_s_to_within_30cm": median(empty_times) if empty_times else None,
        }
    return summaries


def save_plot(root, summary, destination):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    diag = summary["closed_loop"]
    contrast_folder = root / "diagnostic-contrast" / "observations"
    have_contrast = "fixed_state_contrast" in summary
    if have_contrast:
        diag = dict(diag, **{"depth-contrast": summary["fixed_state_contrast"]["closed_loop"]["closed-loop"]})
    models = ["parent", "same-side-2400", "swap-side-2400"]
    labels = ["Parent", "Same side", "Side swap"]
    if have_contrast:
        models.append("depth-contrast")
        labels.append("Turn contrast")
    colors = ["#475569", "#4181a0", "#b67436", "#14806d"][:len(models)]

    report = read((contrast_folder if have_contrast else root / "diagnostic" / "observations") / "result.json")
    tags = ["fit-radius29@update-1200", "fit-swap-side@update-2400"]
    colors_action = [colors[0], colors[2]]
    action_labels = ["Parent", "Side swap"]
    if have_contrast:
        tags.append("fit-depth-contrast@update-2400")
        colors_action.append(colors[3])
        action_labels.append("Turn contrast")

    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.5), layout="constrained")
    a, b, c = axes
    for i, (name, label, color) in enumerate(zip(models, labels, colors, strict=True)):
        a.bar(i, diag[name]["both_sides_safe"], width=.62, color=color)
        a.text(i, diag[name]["both_sides_safe"] + .15, str(diag[name]["both_sides_safe"]), ha="center", fontsize=10)
        travel_time = diag[name]["empty_median_time_s_to_within_30cm"]
        if travel_time is not None:
            c.bar(i, travel_time, width=.62, color=color)
            c.text(i, travel_time + .2, f"{travel_time:.1f}", ha="center", fontsize=10)
    for tag, name, color in zip(tags, action_labels, colors_action, strict=True):
        delta = [row["actions"][tag]["angular_rad_s"][0] - row["actions"][tag]["angular_rad_s"][1]
                 for row in report["observations"]]
        distances = [min(row["clearance_m"]) for row in report["observations"]]
        b.scatter(distances, delta, color=color, s=19, alpha=.68, label=name)
    b.axhline(0, color="#64748b", linewidth=1)
    b.set(xlabel="Nearer box clearance (m)", ylabel="Left minus right turn (rad/s)", title="Depth-only swap response")
    b.legend(frameon=False, fontsize=8)
    a.set(ylim=(0, 12.5), ylabel="Pairs (of 12)", title="Both sides safely completed")
    c.set(ylabel="Seconds to within 30 cm", title="No-box travel time")
    for ax in (a, c):
        ax.set_xticks(range(len(models)), labels, rotation=18, ha="right")
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#e9edf0")
    for ax in axes:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    fig.savefig(destination, dpi=170, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--plot", type=Path)
    args = parser.parse_args()
    value = {
        "train": train_stats(args.root),
        "open_loop": observations(args.root / "diagnostic" / "observations"),
        "closed_loop": closed_loops(args.root),
    }
    if (args.root / "diagnostic-contrast" / "closed-loop" / "result.json").is_file():
        value["fixed_state_contrast"] = {
            "open_loop": observations(args.root / "diagnostic-contrast" / "observations"),
            "closed_loop": closed_loops(args.root, "diagnostic-contrast"),
        }
    if args.plot:
        save_plot(args.root, value, args.plot)
    args.out.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
