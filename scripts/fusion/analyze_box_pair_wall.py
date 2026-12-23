"""Draw and quantify the fixed Lab wall failure with synchronized guidance and wheel commands."""

import argparse
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle
import numpy as np

from office_nav.fusion.box_pairs import COLLISION_RADIUS_M
from office_nav.fusion.contract import ActionContract
from isaaclab_ext.make_fusion_mesh import WALL_T
from isaaclab_ext.paired_box_rollout import command_speeds


def clearance(points, layout):
    x, y = points.T
    left, bottom, right, top = layout["bounds"]
    distances = [np.minimum.reduce([x - left, right - x, y - bottom, top - y]) - WALL_T / 2]
    for l, b, r, t in layout["boxes"]:
        distances.append(np.hypot(np.maximum.reduce([l - x, x - r, np.zeros_like(x)]),
                                  np.maximum.reduce([b - y, y - t, np.zeros_like(y)])))
    return np.min(distances, axis=0) - COLLISION_RADIUS_M


def route_clearance(points, layout):
    lines = [np.linspace(a, b, 1 + math.ceil(math.dist(a, b) / .01)) for a, b in zip(points, points[1:])]
    return float(clearance(np.concatenate(lines), layout).min())


def run(root, task_id, out):
    bank = json.loads((root / "box-val.json").read_text(encoding="utf-8"))
    task = next(task for task in bank["tasks"] if task["id"] == task_id)
    layout = bank["layouts"][task["layout_id"]]
    trace = [json.loads(line) for line in (root / "trace.jsonl").read_text(encoding="utf-8").splitlines()]
    rows = [row for row in trace if row["id"] == task_id]
    if not rows:
        raise ValueError("Wall case missing from trace")
    result = json.loads((root / "result.json").read_text(encoding="utf-8"))
    episode = next(episode for episode in result["episodes"] if episode["task_id"] == task_id)
    xy = np.asarray([row["xy_before"] for row in rows])
    post_xy = np.asarray([rows[-1]["x_m"], rows[-1]["y_m"]])
    targets = np.asarray([row["target_xy"] for row in rows])
    command = np.asarray([row["action"] for row in rows])
    wall = np.asarray([row["wall_clearance_m"] for row in rows])
    time = (np.arange(len(rows)) / ActionContract().control_hz)
    goal_distance = np.linalg.norm(xy - task["goal_xy"], axis=1)
    target_at_end = np.linalg.norm(targets - task["goal_xy"], axis=1) < .01
    first_endpoint = next((index for index, matches in enumerate(target_at_end) if matches), 0)
    first_final = next((index for index, row in enumerate(rows) if row["state_before"][-1] > .5), None)
    near = int(np.argmin(goal_distance))
    guide = np.asarray([route_clearance((position, target), layout) for position, target in zip(xy, targets)])
    forward, turn = command_speeds(command)
    speed = np.asarray([row["actual_linear_mps"] for row in rows])
    corner = [first_endpoint, near, len(rows) - 1]
    report = {
        "id": task_id, "checkpoint": result["models"], "collision_sources": episode.get("collision_sources", []),
        "collision_time_s": episode["steps"] / ActionContract().control_hz,
        "static_route_min_clearance_m": route_clearance(task["reference_xy"], layout),
        "terminal_pose_mode_entered": first_final is not None,
        "first_endpoint_goal_distance_m": float(goal_distance[first_endpoint]),
        "lookahead_min_clearance_m_before_endpoint": float(guide[:first_endpoint+1].min()),
        "endpoint_target_min_ray_clearance_m_until_nearest": float(guide[first_endpoint:max(near, first_endpoint)+1].min()),
        "max_recomputed_wall_error_m": float(np.max(np.abs(wall - clearance(xy, layout)))),
        "closest_box_clearance_m": min(row["box_clearance_m"] for row in rows),
        "key_steps": [{
            "label": label, "t_s": float(time[index]), "goal_distance_m": float(goal_distance[index]),
            "wall_clearance_m": float(wall[index]), "guide_line_clearance_m": float(guide[index]),
            "command_forward_mps": float(forward[index]), "actual_linear_mps": float(speed[index]),
            "command_turn_rad_s": float(turn[index]), "xy": xy[index].tolist(), "target": targets[index].tolist(),
        } for label, index in zip(("endpoint_is_active_target", "nearest_goal", "before_collision"), corner, strict=True)],
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "wall-summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), layout="constrained")
    main, zoom = axes
    wall_color = "#64748b"
    route = np.asarray(task["reference_xy"])
    for ax in axes:
        for l, b, r, t in layout["boxes"]:
            ax.add_patch(Rectangle((l, b), r-l, t-b, color=wall_color, alpha=.65))
        ax.axhspan(layout["bounds"][3] - WALL_T / 2, layout["bounds"][3], color=wall_color, alpha=.65)
        ax.axhline(layout["bounds"][3] - WALL_T / 2 - COLLISION_RADIUS_M, linestyle=":", color=wall_color)
        cx, cy, _ = task["obstacle"]["center"]
        dx, dy, _ = task["obstacle"]["size"]
        ax.add_patch(Rectangle((cx - dx/2, cy - dy/2), dx, dy, color="#e59b39", label="Low box"))
        ax.plot(route[:, 0], route[:, 1], "--", color="#3c718a", label="Static reference")
        ax.plot(xy[:first_endpoint+1, 0], xy[:first_endpoint+1, 1], color="#0c756c", label="Policy before endpoint target")
        ax.plot(xy[first_endpoint:, 0], xy[first_endpoint:, 1], color="#a44351", label="Endpoint target active")
        ax.scatter(*task["goal_xy"], s=85, c="#295da2", marker="*", label="Final goal", zorder=6)
        ax.scatter(*post_xy, s=40, c="#a1222b", marker="x", zorder=6, label="Wall contact")
        ax.set(xlabel="X (m)", ylabel="Y (m)", aspect="equal")
    main.set(title="Fixed Lab box case 0002", xlim=(.15, 4.25), ylim=(-1.3, 2.09))
    zoom.set(title="Approach to endpoint and wall contact", xlim=(2.85, 4.25), ylim=(.52, 2.08))
    markers = {first_endpoint: ("Endpoint becomes target", (7, 8)),
               len(rows) - 1: ("Closest before contact" if near == len(rows) - 1 else "Before contact", (-118, 3))}
    markers.setdefault(near, ("Closest to goal", (7, -13)))
    for index, (label, shift) in markers.items():
        zoom.plot([xy[index, 0], targets[index, 0]], [xy[index, 1], targets[index, 1]], ":", color="#537cab", alpha=.7)
        zoom.scatter(*xy[index], s=26, color="#77313d", zorder=5)
        zoom.annotate(label, xy[index], xytext=shift, textcoords="offset points", fontsize=8, color="#374151")
    zoom.add_patch(Circle(post_xy, COLLISION_RADIUS_M, fill=False, linestyle="--", linewidth=1, color="#a44351"))
    main.legend(loc="lower right", fontsize=8, frameon=False)
    fig.savefig(out / "wall-0002.png", dpi=160, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--case", default="validation-box-0002")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.root, args.case, args.out)
