#!/usr/bin/env bash
# Isolated drive test: send /cmd_vel forward for 3 seconds and check displacement direction against heading.
source /opt/ros/humble/setup.bash
python3 - <<'EOF'
import math, time
import numpy as np
import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry

rclpy.init()
node = rclpy.create_node("drive_test")
pub = node.create_publisher(Twist, "/cmd_vel", 10)
state = {}

def cb(m):
    p = m.pose.pose.position
    q = m.pose.pose.orientation
    yaw = math.atan2(2*(q.w*q.z + q.x*q.y), 1 - 2*(q.y*q.y + q.z*q.z))
    state["pose"] = (p.x, p.y, yaw)

node.create_subscription(Odometry, "/odom", cb, 10)
t0 = time.time()
while "pose" not in state and time.time() - t0 < 8:
    rclpy.spin_once(node, timeout_sec=0.2)

start = state["pose"]
print(f"Start: ({start[0]:.3f}, {start[1]:.3f}) heading {math.degrees(start[2]):.1f}°", flush=True)

cmd = Twist(); cmd.linear.x = 0.2
t0 = time.time()
while time.time() - t0 < 3.0:
    pub.publish(cmd)
    rclpy.spin_once(node, timeout_sec=0.05)

pub.publish(Twist())
time.sleep(0.5)
rclpy.spin_once(node, timeout_sec=0.5)
end = state["pose"]
dx, dy = end[0]-start[0], end[1]-start[1]
moved = math.hypot(dx, dy)
move_dir = math.degrees(math.atan2(dy, dx)) if moved > 0.01 else float("nan")
dyaw = math.degrees((end[2]-start[2] + math.pi) % (2*math.pi) - math.pi)
print(f"End: ({end[0]:.3f}, {end[1]:.3f}) heading {math.degrees(end[2]):.1f}°", flush=True)
print(f"Displacement {moved:.3f}m  Direction {move_dir:.1f}°  Rotation {dyaw:.1f}°", flush=True)
expected = math.degrees(start[2])
err = abs((move_dir - expected + 180) % 360 - 180) if moved > 0.01 else 999
print(f"Direction-heading error {err:.1f}°", flush=True)
print("PASS: forward drive normal" if (moved > 0.2 and err < 30 and abs(dyaw) < 45) else "FAIL: drive pipeline abnormal", flush=True)
node.destroy_node()
rclpy.shutdown()
EOF
