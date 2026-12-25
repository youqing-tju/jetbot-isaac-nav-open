#!/usr/bin/env bash
# LiDAR statistics: minimum distance distribution to identify phantom self-occlusion obstacles.
source /opt/ros/humble/setup.bash
python3 - <<'EOF'
import time
import numpy as np
import rclpy
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan

rclpy.init()
node = rclpy.create_node("scan_stat")
got = []

node.create_subscription(LaserScan, "/scan", lambda m: got.append(np.array(m.ranges)),
                         qos_profile_sensor_data)
t0 = time.time()
while not got and time.time() - t0 < 5:
    rclpy.spin_once(node, timeout_sec=0.2)
if not got:
    print("NO SCAN RECEIVED")
else:
    s = got[-1]
    print(f"beams={len(s)} min={s.min():.3f} mean={s.mean():.2f}")
    for th in (0.13, 0.2, 0.3, 0.5, 1.0):
        print(f"  beams < {th}: {(s < th).sum()}")
node.destroy_node()
rclpy.shutdown()
EOF
