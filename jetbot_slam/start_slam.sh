#!/bin/bash
set -e
source /home/admin/jetbot_slam/common.sh
single_instance slam
python3 /home/admin/jetbot_slam/wait_ready.py scan
exec ros2 launch slam_toolbox online_async_launch.py slam_params_file:=/home/admin/jetbot_slam/config/slam_toolbox.yaml use_sim_time:=true
