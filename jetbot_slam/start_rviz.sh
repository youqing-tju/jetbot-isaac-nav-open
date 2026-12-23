#!/bin/bash
set -e
source /home/admin/jetbot_slam/common.sh
single_instance rviz
desktop_environment
python3 /home/admin/jetbot_slam/wait_ready.py map
exec rviz2 -d /home/admin/jetbot_slam/rviz/jetbot.rviz --ros-args -p use_sim_time:=true
