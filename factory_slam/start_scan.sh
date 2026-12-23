#!/bin/bash
# Convert the Isaac Sim RTX LiDAR cloud into /scan and complete the TF chain for the factory.
#
# Isaac Sim already publishes odom -> base_link; this launcher only has to add the static
# base_link -> lidar_link link that the LiDAR sensor frame is expressed in, then run the
# accepted pointcloud_to_laserscan node with the factory height slice.
set -e
source /home/admin/factory_slam/common.sh
single_instance scan

tf_pid=''
filter_pid=''
scan_pid=''
cleanup() {
  trap - INT TERM EXIT
  [[ -z "$scan_pid" ]] || kill -TERM -- "-$scan_pid" 2>/dev/null || true
  [[ -z "$filter_pid" ]] || kill -TERM -- "-$filter_pid" 2>/dev/null || true
  [[ -z "$tf_pid" ]] || kill -TERM -- "-$tf_pid" 2>/dev/null || true
  wait 2>/dev/null || true
}
trap cleanup INT TERM EXIT

setsid ros2 run tf2_ros static_transform_publisher \
  --x 0 --y 0 --z "$FACTORY_LIDAR_Z" --roll 0 --pitch 0 --yaw 0 \
  --frame-id "$FACTORY_BASE_FRAME" --child-frame-id "$FACTORY_LIDAR_FRAME" &
tf_pid=$!

# Gravity-aligned slice: drops the ground returns that a tilted chassis would otherwise turn
# into phantom free-space rays far outside the factory walls.
setsid python3 "$FACTORY_SLAM_DIR/cloud_filter.py" \
  --ros-args -p use_sim_time:=true -p cloud_in:=/point_cloud -p cloud_out:=/point_cloud_level \
  -p odom_frame:=odom -p band:=0.10 &
filter_pid=$!

setsid ros2 run pointcloud_to_laserscan pointcloud_to_laserscan_node \
  --ros-args -r cloud_in:=/point_cloud_level -r scan:=/scan \
  --params-file "$FACTORY_SLAM_DIR/config/pointcloud_to_laserscan_factory.yaml" &
scan_pid=$!

wait "$scan_pid"
