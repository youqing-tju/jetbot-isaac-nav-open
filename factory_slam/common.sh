#!/bin/bash
# Source this from each factory-scene SLAM launcher. All DDS participants run as admin.
# Mirrors /home/admin/jetbot_slam/common.sh, but keeps its own lock/pid directory so the
# factory chain and the small JetBot scene never share launcher state.
if [[ $(id -u) -eq 0 ]]; then
  exec runuser -u admin -- "$0" "$@"
fi
if [[ $(id -un) != admin ]]; then
  echo 'Run this launcher as admin.' >&2
  exit 1
fi
source /opt/ros/humble/setup.bash
source /home/admin/ros2_ws/install/setup.bash
# ROS_DOMAIN_ID can be set by the caller (one domain per pipeline for parallel instances); defaults to 0.
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-0}"
export ROS_LOCALHOST_ONLY=0 RMW_IMPLEMENTATION=rmw_fastrtps_cpp

# Scene under test: the handover scene is never overwritten, SLAM always runs on the derived file.
export FACTORY_HANDOVER_SCENE="${FACTORY_HANDOVER_SCENE:-/home/admin/factory_scene/factory_dynamic_1.usd}"
export FACTORY_SLAM_DIR="${FACTORY_SLAM_DIR:-/home/admin/factory_slam}"
export FACTORY_SLAM_SCENE="${FACTORY_SLAM_SCENE:-$FACTORY_SLAM_DIR/factory_slam_1.usd}"
export FACTORY_LOCK_DIR="${FACTORY_LOCK_DIR:-/home/admin/.cache/factory_slam}"
export FACTORY_MOVE_OBSTACLE="${FACTORY_MOVE_OBSTACLE:-0}"
export FACTORY_GEOMETRY_CHECK="${FACTORY_GEOMETRY_CHECK:-1}"

# TF frames measured live on the derived scene:
#   Isaac Sim publishes odom -> base_link (dynamic odometry), odom -> chassis (same pose) and
#   chassis -> left_wheel/right_wheel.  The RTX LiDAR sits 0.2 m above the chassis origin, so the
#   static link that completes the SLAM chain is base_link -> lidar_link at z = 0.2 m.
# FACTORY_BASE_FRAME must match base_frame in config/slam_toolbox_factory.yaml (checked at launch).
export FACTORY_BASE_FRAME="${FACTORY_BASE_FRAME:-base_link}"
export FACTORY_LIDAR_FRAME="${FACTORY_LIDAR_FRAME:-lidar_link}"
export FACTORY_LIDAR_Z="${FACTORY_LIDAR_Z:-0.2}"

# Parallel instances (2026-10-11): FACTORY_INSTANCE distinguishes instances of the same pipeline.
# Default is ROS_DOMAIN_ID: one domain per independent simulation pipeline, with separate lock/pid files;
# if unset, it remains 0, preserving single-instance behavior.
export FACTORY_INSTANCE="${FACTORY_INSTANCE:-$ROS_DOMAIN_ID}"

mkdir -p "$FACTORY_SLAM_DIR/logs" "$FACTORY_LOCK_DIR"

single_instance() {
  local tag="$1.$FACTORY_INSTANCE"
  exec 9>"$FACTORY_LOCK_DIR/$tag.lock"
  flock -n 9 || { echo "$1 is already running (instance $FACTORY_INSTANCE)." >&2; exit 1; }
  printf '%s %s\n' "$$" "$(awk '{print $22}' /proc/$$/stat)" > "$FACTORY_LOCK_DIR/$tag.pid"
}

desktop_environment() {
  export DISPLAY="${DISPLAY:-:1}"
  export XDG_RUNTIME_DIR=/run/user/1000
  if [[ -z ${XAUTHORITY:-} ]]; then
    XAUTHORITY=$(find /tmp -maxdepth 1 -name 'xauth_*' -user admin -printf '%T@ %p\n' | sort -nr | head -1 | cut -d' ' -f2-)
    export XAUTHORITY
  fi
}
