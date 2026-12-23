#!/bin/bash
set -e
if [[ $(id -u) -eq 0 ]]; then exec runuser -u admin -- bash "$0" "$@"; fi
source "$(dirname "$0")/common.sh"
source /opt/ros/humble/setup.bash
source "$JETBOT_OFFICE_DATA/ros_install/setup.bash"
exec ros2 run pointcloud_to_laserscan pointcloud_to_laserscan_node --ros-args -r cloud_in:=/point_cloud -r scan:=/scan -p min_height:=-0.05 -p max_height:=0.05 -p range_min:=0.05 -p range_max:=30.0 -p scan_time:=0.1 -p skip_empty_clouds:=true -p use_sim_time:=true
