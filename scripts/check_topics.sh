#!/usr/bin/env bash
# 话题链路自检：在系统 ROS2 侧运行，验证 run_sim 的桥是否在工作
source /opt/ros/humble/setup.bash
echo "== topics =="
timeout 5 ros2 topic list
echo "== /scan 一帧（best_effort QoS）=="
timeout 6 ros2 topic echo --once --qos-reliability best_effort /scan | head -8
echo "== /odom 频率 =="
timeout 6 ros2 topic hz /odom 2>&1 | head -4
