#!/usr/bin/env python3
"""Bounded startup checks so SLAM/RViz never start on empty data (factory scene).

    python3 wait_ready.py scan   # waits for a /scan with finite ranges whose frame reaches odom
    python3 wait_ready.py map    # waits for a non-empty OccupancyGrid on /map
"""
import math
import sys
import time

import rclpy
from nav_msgs.msg import OccupancyGrid
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import LaserScan
from tf2_ros import Buffer, TransformListener

ODOM_FRAME = 'odom'

rclpy.init()
node = rclpy.create_node('factory_wait_ready')
mode = sys.argv[1]
ready = [False]
buffer = Buffer()
listener = TransformListener(buffer, node)


def on_scan(msg):
    if any(math.isfinite(x) and msg.range_min <= x <= msg.range_max for x in msg.ranges):
        ready[0] = buffer.can_transform(ODOM_FRAME, msg.header.frame_id, Time.from_msg(msg.header.stamp))


def on_grid(msg):
    ready[0] = msg.info.width > 0 and msg.info.height > 0 and len(msg.data) > 0 and any(v >= 0 for v in msg.data)


if mode == 'scan':
    node.create_subscription(LaserScan, '/scan', on_scan, qos_profile_sensor_data)
else:
    node.create_subscription(OccupancyGrid, '/map', on_grid,
                             QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))

deadline = time.monotonic() + 120
while not ready[0] and time.monotonic() < deadline:
    rclpy.spin_once(node, timeout_sec=.1)
node.destroy_node()
rclpy.shutdown()
if not ready[0]:
    raise SystemExit(f'Timeout waiting for valid {mode}; inspect upstream logs.')
print(f'Valid {mode} ready.', flush=True)
