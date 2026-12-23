#!/bin/bash
# Source this from each JetBot launcher. All DDS participants run as admin.
if [[ $(id -u) -eq 0 ]]; then
  exec runuser -u admin -- "$0" "$@"
fi
if [[ $(id -un) != admin ]]; then
  echo 'Run this launcher as admin.' >&2
  exit 1
fi
source /opt/ros/humble/setup.bash
source /home/admin/ros2_ws/install/setup.bash
export ROS_DOMAIN_ID=0 ROS_LOCALHOST_ONLY=0 RMW_IMPLEMENTATION=rmw_fastrtps_cpp
mkdir -p /home/admin/jetbot_slam/logs /home/admin/.cache/jetbot

single_instance() {
  exec 9>"/home/admin/.cache/jetbot/$1.lock"
  flock -n 9 || { echo "$1 is already running." >&2; exit 1; }
  printf '%s %s\n' "$$" "$(awk '{print $22}' /proc/$$/stat)" > "/home/admin/.cache/jetbot/$1.pid"
}

desktop_environment() {
  export DISPLAY="${DISPLAY:-:1}"
  export XDG_RUNTIME_DIR=/run/user/1000
  if [[ -z ${XAUTHORITY:-} ]]; then
    XAUTHORITY=$(find /tmp -maxdepth 1 -name 'xauth_*' -user admin -printf '%T@ %p\n' | sort -nr | head -1 | cut -d' ' -f2-)
    export XAUTHORITY
  fi
}
