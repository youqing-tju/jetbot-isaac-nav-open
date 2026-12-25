#!/bin/bash
# Publish base_link -> lidar_link static TF (z=0.2 m, matches legacy start_scan.sh).
# Isaac publishes only odom/chassis/wheels; LiDAR point cloud frame lidar_link needs this additional transform.
#   bash scenes/start_c_tf.sh
source /opt/ros/humble/setup.bash
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-43}"
export RMW_IMPLEMENTATION="${RMW_IMPLEMENTATION:-rmw_fastrtps_cpp}"
exec ros2 run tf2_ros static_transform_publisher \
  --x 0 --y 0 --z 0.2 --roll 0 --pitch 0 --yaw 0 \
  --frame-id base_link --child-frame-id lidar_link
