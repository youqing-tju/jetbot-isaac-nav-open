#!/usr/bin/env python3
"""Save the live Office SLAM map and basic occupancy metrics."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np


def write_pgm(grid, path):
    data = np.asarray(grid.data, dtype=np.int16).reshape(grid.info.height, grid.info.width)
    image = np.full(data.shape, 205, dtype=np.uint8)
    image[data == 0] = 254
    image[data >= 50] = 0
    image = np.flipud(image)
    Path(path).write_bytes(
        f"P5\n{grid.info.width} {grid.info.height}\n255\n".encode("ascii") + image.tobytes()
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--timeout", type=float, default=30.0)
    args = parser.parse_args()

    import rclpy
    from nav_msgs.msg import OccupancyGrid
    from rclpy.qos import DurabilityPolicy, QoSProfile

    rclpy.init(args=["--ros-args", "-p", "use_sim_time:=true"])
    node = rclpy.create_node("office_slam_map_saver")
    grids = []
    node.create_subscription(
        OccupancyGrid, "/map", grids.append,
        QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL),
    )
    deadline = time.monotonic() + args.timeout
    while not grids and time.monotonic() < deadline:
        rclpy.spin_once(node, timeout_sec=0.1)
    if not grids:
        raise RuntimeError("No /map received from slam_toolbox")
    grid = grids[-1]
    args.out.mkdir(parents=True, exist_ok=True)
    pgm = args.out / "office_slam.pgm"
    yaml_path = args.out / "office_slam.yaml"
    write_pgm(grid, pgm)
    yaml_path.write_text(
        f"image: {pgm.name}\n"
        f"resolution: {grid.info.resolution}\n"
        f"origin: [{grid.info.origin.position.x}, {grid.info.origin.position.y}, 0.0]\n"
        "negate: 0\noccupied_thresh: 0.65\nfree_thresh: 0.196\nmode: trinary\n",
        encoding="utf-8",
    )
    data = np.asarray(grid.data, dtype=np.int16).reshape(grid.info.height, grid.info.width)
    metrics = {
        "width": grid.info.width,
        "height": grid.info.height,
        "resolution": grid.info.resolution,
        "origin": [grid.info.origin.position.x, grid.info.origin.position.y],
        "occupied_cells": int((data >= 50).sum()),
        "free_cells": int((data == 0).sum()),
        "unknown_cells": int((data < 0).sum()),
    }
    (args.out / "office_slam.json").write_text(
        json.dumps(metrics, indent=2) + "\n", encoding="utf-8",
    )
    print(json.dumps(metrics, indent=2))
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
