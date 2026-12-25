#!/bin/bash
# Publish static camera TF:
#   base_link -> camera_link           (x=0.09, z=0.13, pitch=-5°)
#    camera_link -> camera_optical_frame (ROS optical frame: x right, y down, z forward)
source /opt/ros/humble/setup.bash
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-43}"
export RMW_IMPLEMENTATION="${RMW_IMPLEMENTATION:-rmw_fastrtps_cpp}"
ros2 run tf2_ros static_transform_publisher \
  --x 0.09 --y 0 --z 0.13 --roll 0 --pitch -5 --yaw 0 \
  --frame-id base_link --child-frame-id camera_link &
P1=$!
ros2 run tf2_ros static_transform_publisher \
  --x 0 --y 0 --z 0 --qx -0.5 --qy 0.5 --qz -0.5 --qw 0.5 \
  --frame-id camera_link --child-frame-id camera_optical_frame &
P2=$!
trap 'kill $P1 $P2 2>/dev/null' INT TERM
wait
