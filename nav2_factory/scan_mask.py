#!/usr/bin/env python3
"""Mask the JetBot antenna self-returns out of /scan (2026-10-10).

The RTX LiDAR slice sees the robot's own antennas: beams 24-27 and 332-335 read a
constant ~0.086 m in every frame (verified over 14k frames).  AMCL already ignores
them via laser_min_range=0.15, but the Nav2 costmap obstacle layers would inflate
them into a phantom bubble around the robot (fatal once inflation_radius > 0.1).

This node republishes /scan as /scan_filtered with sub-0.12m returns removed
(/scan itself, produced by the teammate chain, is left untouched).

    python3 nav2_factory/scan_mask.py
"""
from __future__ import annotations

import math

import rclpy
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan

MASK_BEAMS = set(range(24, 28)) | set(range(332, 336))
RANGE_MIN = 0.12


def main():
    rclpy.init(args=['--ros-args', '-p', 'use_sim_time:=true'])
    node = rclpy.create_node('scan_selfreturn_mask')
    pub = node.create_publisher(LaserScan, '/scan_filtered', qos_profile_sensor_data)

    def on_scan(m):
        m.ranges = [float('inf') if (i in MASK_BEAMS or (math.isfinite(r) and r < RANGE_MIN))
                    else r for i, r in enumerate(m.ranges)]
        pub.publish(m)

    node.create_subscription(LaserScan, '/scan', on_scan, qos_profile_sensor_data)
    print('scan_selfreturn_mask: /scan -> /scan_filtered (masking beams 24-27,332-335 and r<0.12m)',
          flush=True)
    rclpy.spin(node)


if __name__ == '__main__':
    main()
