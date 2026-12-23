"""Load and validate the Office Nav2 parameter file."""

from __future__ import annotations

from pathlib import Path

import yaml


def load_nav2_config(path):
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    amcl = data["amcl"]["ros__parameters"]
    if (amcl["base_frame_id"], amcl["odom_frame_id"], amcl["global_frame_id"]) != (
        "base_link", "odom", "map"
    ):
        raise ValueError("Office Nav2 frames must be map -> odom -> base_link")
    controller = data["controller_server"]["ros__parameters"]
    if controller["general_goal_checker"]["xy_goal_tolerance"] != 0.15:
        raise ValueError("Office Nav2 action must use the standard 15 cm goal tolerance")
    if abs(controller["general_goal_checker"]["yaw_goal_tolerance"] - 0.35) > 1e-6:
        raise ValueError("Office Nav2 action must use the standard 20 degree yaw tolerance")
    for name in ("local_costmap", "global_costmap"):
        block = data[name][name]["ros__parameters"]
        if block["obstacle_layer"]["scan"]["topic"] != "/scan_filtered":
            raise ValueError("Office Nav2 costmaps must use scan_filtered")
        if block["robot_radius"] != 0.12:
            raise ValueError("Office Nav2 robot radius must match the PPO contract")
    return data
