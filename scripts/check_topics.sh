#!/usr/bin/env bash
# Topic pipeline self-check: run with system ROS2 to verify run_sim bridge.
source /opt/ros/humble/setup.bash
echo "== topics =="
timeout 5 ros2 topic list
echo "== /scan one frame (best_effort QoS)=="
timeout 6 ros2 topic echo --once --qos-reliability best_effort /scan | head -8
echo "== /odom rate =="
timeout 6 ros2 topic hz /odom 2>&1 | head -4
