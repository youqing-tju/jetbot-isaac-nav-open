#!/usr/bin/env bash
# General navigation probe: bash nav_probe.sh <goal_x> <goal_y>
# Use NavigateToPose action (explicit feedback), track map-frame pose and arrival.
source /opt/ros/humble/setup.bash
source /home/admin/jetbot-isaac-nav/ros2_ws/install/setup.bash

GX=${1:?Usage: nav_probe.sh <x> <y>}
GY=${2:?}

GX=$GX GY=$GY python3 - <<'EOF'
import math, os, time
import rclpy
from action_msgs.msg import GoalStatus
from geometry_msgs.msg import PoseStamped
from nav2_msgs.action import NavigateToPose
from rclpy.action import ActionClient
from tf2_ros import Buffer, TransformListener

rclpy.init()
node = rclpy.create_node("nav_probe")
tf_buffer = Buffer()
TransformListener(tf_buffer, node)
gx, gy = float(os.environ["GX"]), float(os.environ["GY"])

client = ActionClient(node, NavigateToPose, "navigate_to_pose")
print("Waiting for navigate_to_pose action server...", flush=True)
if not client.wait_for_server(timeout_sec=15):
    print("RESULT: NO_SERVER", flush=True)
    raise SystemExit(1)

goal = NavigateToPose.Goal()
goal.pose.header.frame_id = "map"
goal.pose.header.stamp = node.get_clock().now().to_msg()
goal.pose.pose.position.x, goal.pose.pose.position.y = gx, gy
goal.pose.pose.orientation.w = 1.0

print(f"Sending goal ({gx}, {gy})", flush=True)
accept_future = client.send_goal_async(goal)
rclpy.spin_until_future_complete(node, accept_future, timeout_sec=15)
handle = accept_future.result()
if handle is None or not handle.accepted:
    print("RESULT: REJECTED", flush=True)
    raise SystemExit(1)
print("Goal accepted; navigating", flush=True)

result_future = handle.get_result_async()
t0 = time.time()
last = 0.0
while time.time() - t0 < 90:
    rclpy.spin_once(node, timeout_sec=0.2)
    if result_future.done():
        status = result_future.result().status
        print(f"RESULT: {'REACHED' if status == GoalStatus.STATUS_SUCCEEDED else f'FAILED(status={status})'}", flush=True)
        break
    now = time.time() - t0
    if now - last >= 3.0:
        last = now
        try:
            tf = tf_buffer.lookup_transform("map", "base_link", rclpy.time.Time())
            x, y = tf.transform.translation.x, tf.transform.translation.y
            print(f"t={now:5.1f}s map_pos=({x:6.2f},{y:6.2f}) dist={math.dist((x, y), (gx, gy)):.2f}", flush=True)
        except Exception as exc:
            print(f"t={now:5.1f}s tf unavailable: {exc}", flush=True)
else:
    print("RESULT: TIMEOUT", flush=True)
node.destroy_node()
rclpy.shutdown()
EOF
