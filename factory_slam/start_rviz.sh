#!/bin/bash
# Open RViz on the factory map once a valid OccupancyGrid exists.
set -e
source /home/admin/factory_slam/common.sh
single_instance rviz
desktop_environment
python3 "$FACTORY_SLAM_DIR/wait_ready.py" map
exec rviz2 -d "$FACTORY_SLAM_DIR/rviz/factory_slam.rviz" --ros-args -p use_sim_time:=true
