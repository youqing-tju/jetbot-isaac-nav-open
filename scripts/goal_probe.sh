#!/usr/bin/env bash
# Navigation smoke test: publish goal (2.2, 2.2), track /odom position, determine arrival.
source /opt/ros/humble/setup.bash
source /home/admin/jetbot-isaac-nav/ros2_ws/install/setup.bash

python3 - <<'EOF'
import math, time
import rclpy
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry

rclpy.init()
node = rclpy.create_node("goal_probe")
pub = node.create_publisher(PoseStamped, "/goal_pose", 10)
state = {"xy": None}
node.create_subscription(Odometry, "/odom",
    lambda m: state.__setitem__("xy", (m.pose.pose.position.x, m.pose.pose.position.y)), 10)

goal = PoseStamped()
goal.header.frame_id = "map"
goal.pose.position.x = 2.2
goal.pose.position.y = 2.2
goal.pose.orientation.w = 1.0

# Wait for DDS discovery, publish three times to avoid loss due to discovery delays.
t_wait = time.time()
while pub.get_subscription_count() == 0 and time.time() - t_wait < 10:
    rclpy.spin_once(node, timeout_sec=0.2)
for _ in range(3):
    pub.publish(goal)
    rclpy.spin_once(node, timeout_sec=0.5)
print("goal sent: (2.2, 2.2)", flush=True)

t0 = time.time()
last_print = 0.0
while time.time() - t0 < 90:
    rclpy.spin_once(node, timeout_sec=0.2)
    xy = state["xy"]
    now = time.time() - t0
    if xy and now - last_print >= 1.0:   # Print once per second; odom is 235 Hz.
        last_print = now
        d = math.dist(xy, (2.2, 2.2))
        print(f"t={now:5.1f}s pos=({xy[0]:6.2f},{xy[1]:6.2f}) dist_to_goal={d:.2f}", flush=True)
        if d < 0.3:
            print("RESULT: REACHED", flush=True)
            break
else:
    print("RESULT: TIMEOUT", flush=True)
node.destroy_node()
rclpy.shutdown()
EOF
