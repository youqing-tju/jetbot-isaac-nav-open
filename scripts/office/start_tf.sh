#!/bin/bash
set -e
if [[ $(id -u) -eq 0 ]]; then exec runuser -u admin -- bash "$0" "$@"; fi
source "$(dirname "$0")/common.sh"
source /opt/ros/humble/setup.bash
exec ros2 run tf2_ros static_transform_publisher --x 0 --y 0 --z 0.30 --roll 0 --pitch 0 --yaw 0 --frame-id base_link --child-frame-id lidar_link
