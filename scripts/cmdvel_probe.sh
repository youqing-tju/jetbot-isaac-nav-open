#!/usr/bin/env bash
# Diagnostic: publish goal while observing actual /cmd_vel and /cmd_vel_nav content.
source /opt/ros/humble/setup.bash
source /home/admin/jetbot-isaac-nav/ros2_ws/install/setup.bash

python3 - <<'EOF'
import time
import rclpy
from geometry_msgs.msg import PoseStamped, Twist

rclpy.init()
node = rclpy.create_node("cmdvel_probe")
pub = node.create_publisher(PoseStamped, "/goal_pose", 10)
last = {}

def mk(name):
    def cb(msg):
        v = (round(msg.linear.x, 4), round(msg.angular.z, 4))
        if v != last.get(name):
            last[name] = v
            print(f"{name}: linear={v[0]} angular={v[1]}", flush=True)
    return cb

node.create_subscription(Twist, "/cmd_vel", mk("cmd_vel"), 10)
node.create_subscription(Twist, "/cmd_vel_nav", mk("cmd_vel_nav"), 10)

goal = PoseStamped()
goal.header.frame_id = "map"
goal.pose.position.x = 2.2
goal.pose.position.y = 2.2
goal.pose.orientation.w = 1.0
for _ in range(10):
    pub.publish(goal)
    rclpy.spin_once(node, timeout_sec=0.3)
print("goal sent", flush=True)

t0 = time.time()
while time.time() - t0 < 25:
    rclpy.spin_once(node, timeout_sec=0.2)
print("done", flush=True)
node.destroy_node()
rclpy.shutdown()
EOF
