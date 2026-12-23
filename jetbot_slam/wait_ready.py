"""Bounded startup checks, preventing SLAM/RViz from starting on empty data."""
import sys
import time
import math
import rclpy
from sensor_msgs.msg import LaserScan
from nav_msgs.msg import OccupancyGrid
from rclpy.qos import qos_profile_sensor_data, QoSProfile, DurabilityPolicy
from rclpy.time import Time
from tf2_ros import Buffer, TransformListener

rclpy.init()
n = rclpy.create_node('jetbot_wait_ready')
mode = sys.argv[1]
ready = [False]
buf = Buffer()
listener = TransformListener(buf, n)
def scan(msg):
    if any(math.isfinite(x) and msg.range_min <= x <= msg.range_max for x in msg.ranges):
        ready[0] = buf.can_transform('odom', msg.header.frame_id, Time.from_msg(msg.header.stamp))
def grid(msg):
    ready[0] = msg.info.width > 0 and msg.info.height > 0 and len(msg.data) > 0
if mode == 'scan':
    sub = n.create_subscription(LaserScan, '/scan', scan, qos_profile_sensor_data)
else:
    sub = n.create_subscription(OccupancyGrid, '/map', grid, QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
deadline = time.monotonic() + 120
while not ready[0] and time.monotonic() < deadline:
    rclpy.spin_once(n, timeout_sec=.1)
n.destroy_node()
rclpy.shutdown()
if not ready[0]:
    raise SystemExit(f'Timeout waiting for valid {mode}; inspect upstream logs.')
print(f'Valid {mode} ready.', flush=True)
