#!/bin/bash
set -e
if [[ $(id -u) -eq 0 ]]; then exec runuser -u admin -- bash "$0" "$@"; fi
source "$(dirname "$0")/common.sh"
source /opt/ros/humble/setup.bash
colcon --log-base "$JETBOT_OFFICE_DATA/ros_logs" build --base-paths "$JETBOT_REPO/ros2_ws/src/pointcloud_to_laserscan" --build-base "$JETBOT_OFFICE_DATA/ros_build" --install-base "$JETBOT_OFFICE_DATA/ros_install" --packages-select pointcloud_to_laserscan
