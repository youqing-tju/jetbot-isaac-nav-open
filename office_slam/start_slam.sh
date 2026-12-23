#!/usr/bin/env bash
set -eo pipefail

REPO="${JETBOT_REPO:-$(cd "$(dirname "$0")/.." && pwd)}"
ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-43}"
export ROS_DOMAIN_ID ROS_LOCALHOST_ONLY=1 RMW_IMPLEMENTATION=rmw_fastrtps_cpp
source /opt/ros/humble/setup.bash
set -u

PARAMS="${SLAM_PARAMS:-$REPO/office_slam/config/slam_toolbox_office.yaml}"
SCAN_TOPIC="${SLAM_SCAN_TOPIC:-/scan_slam}"
LOCK="/tmp/jetbot_office_slam_${ROS_DOMAIN_ID}.lock"
exec 9>"$LOCK"
flock -n 9 || { echo "Office SLAM is already running on domain $ROS_DOMAIN_ID" >&2; exit 1; }

mask_pid=""
cleanup() {
  [[ -z "$mask_pid" ]] || kill -TERM "$mask_pid" 2>/dev/null || true
  [[ -z "$mask_pid" ]] || wait "$mask_pid" 2>/dev/null || true
}
trap cleanup EXIT INT TERM

if [[ -n "${SLAM_CART_BOUNDS:-}" ]]; then
  python3 "$REPO/office_slam/scan_mask.py" --bounds "$SLAM_CART_BOUNDS" \
    >"/tmp/jetbot_office_slam_mask_${ROS_DOMAIN_ID}.log" 2>&1 &
  mask_pid=$!
fi

for _ in $(seq 1 150); do
  if timeout 3 ros2 topic list 2>/dev/null | grep -qx "$SCAN_TOPIC"; then
    break
  fi
  sleep 0.2
done

setsid ros2 launch slam_toolbox online_async_launch.py \
  slam_params_file:="$PARAMS" use_sim_time:=true &
slam_pid=$!
printf '%s\n' "$slam_pid" >"/tmp/jetbot_office_slam_${ROS_DOMAIN_ID}.pid"
wait "$slam_pid"
