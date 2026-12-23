#!/usr/bin/env python3
"""Mask task-defined dynamic-cart regions from the SLAM scan copy."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np


def ray_intersects_aabb(origin, angle, box):
    x, y = origin
    dx, dy = math.cos(angle), math.sin(angle)
    xmin, ymin, xmax, ymax = box
    near, far = 0.0, math.inf
    for start, delta, low, high in ((x, dx, xmin, xmax), (y, dy, ymin, ymax)):
        if abs(delta) < 1e-12:
            if start < low or start > high:
                return False
            continue
        first = (low - start) / delta
        second = (high - start) / delta
        near = max(near, min(first, second))
        far = min(far, max(first, second))
        if near > far:
            return False
    return far >= 0.0


def mask_ranges(ranges, angles, origin, box):
    masked = np.asarray(ranges, dtype=float).copy()
    for index, angle in enumerate(angles):
        if math.isfinite(masked[index]) and ray_intersects_aabb(origin, float(angle), box):
            masked[index] = math.inf
    return masked


def _load_bounds(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if "cart_swept_xy_bounds" in data:
        return [tuple(data["cart_swept_xy_bounds"])]
    if "bounds" in data:
        return [tuple(item) for item in data["bounds"]]
    raise ValueError("Cart mask file must contain cart_swept_xy_bounds or bounds")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bounds", required=True, type=Path)
    args = parser.parse_args()
    bounds = _load_bounds(args.bounds)

    import rclpy
    from geometry_msgs.msg import PointStamped
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import LaserScan
    from tf2_geometry_msgs import do_transform_point
    from tf2_ros import Buffer, TransformListener

    rclpy.init(args=["--ros-args", "-p", "use_sim_time:=true"])
    node = rclpy.create_node("office_slam_scan_mask")
    buffer = Buffer()
    TransformListener(buffer, node)
    publisher = node.create_publisher(LaserScan, "/scan_slam", qos_profile_sensor_data)

    def on_scan(message):
        output = LaserScan()
        output.header = message.header
        output.angle_min = message.angle_min
        output.angle_max = message.angle_max
        output.angle_increment = message.angle_increment
        output.time_increment = message.time_increment
        output.scan_time = message.scan_time
        output.range_min = message.range_min
        output.range_max = message.range_max
        output.intensities = message.intensities
        output.ranges = list(message.ranges)
        try:
            transform = buffer.lookup_transform(
                message.header.frame_id, "map", rclpy.time.Time.from_msg(message.header.stamp),
            )
        except Exception:
            publisher.publish(output)
            return
        origin = (transform.transform.translation.x, transform.transform.translation.y)
        laser_boxes = []
        for xmin, ymin, xmax, ymax in bounds:
            corners = []
            for x, y in ((xmin, ymin), (xmax, ymin), (xmax, ymax), (xmin, ymax)):
                point = PointStamped()
                point.header.frame_id = "map"
                point.header.stamp = message.header.stamp
                point.point.x = x
                point.point.y = y
                point.point.z = 0.0
                transformed = do_transform_point(point, transform).point
                corners.append((transformed.x, transformed.y))
            laser_boxes.append((
                min(item[0] for item in corners), min(item[1] for item in corners),
                max(item[0] for item in corners), max(item[1] for item in corners),
            ))
        angles = message.angle_min + np.arange(len(message.ranges)) * message.angle_increment
        for box in laser_boxes:
            output.ranges = mask_ranges(output.ranges, angles, origin, box).tolist()
        publisher.publish(output)

    node.create_subscription(LaserScan, "/scan", on_scan, qos_profile_sensor_data)
    print(f"office_slam_scan_mask: /scan -> /scan_slam bounds={bounds}", flush=True)
    rclpy.spin(node)


if __name__ == "__main__":
    main()
