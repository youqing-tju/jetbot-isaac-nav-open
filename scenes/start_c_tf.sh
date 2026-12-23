#!/bin/bash
# 发布 base_link -> lidar_link 静态 TF（z=0.2 m，与旧仓库 start_scan.sh 一致）。
# Isaac 只发布 odom/chassis/wheels，激光点云 frame 为 lidar_link，需要这一步补链。
#   bash scenes/start_c_tf.sh
source /opt/ros/humble/setup.bash
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-43}"
export RMW_IMPLEMENTATION="${RMW_IMPLEMENTATION:-rmw_fastrtps_cpp}"
exec ros2 run tf2_ros static_transform_publisher \
  --x 0 --y 0 --z 0.2 --roll 0 --pitch 0 --yaw 0 \
  --frame-id base_link --child-frame-id lidar_link
