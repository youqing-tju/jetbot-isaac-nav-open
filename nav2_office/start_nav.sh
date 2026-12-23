#!/usr/bin/env bash
set -eo pipefail

REPO="${JETBOT_REPO:-$(cd "$(dirname "$0")/../.." && pwd)}"
ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-43}"
export ROS_DOMAIN_ID ROS_LOCALHOST_ONLY=1 RMW_IMPLEMENTATION=rmw_fastrtps_cpp
source /opt/ros/humble/setup.bash
set -u

PARAMS="${NAV2_PARAMS:-$REPO/nav2_office/config/nav2_params.yaml}"
MAP="${NAV2_MAP:-$REPO/nav2_office/map/office_nav.yaml}"
LOCK="/tmp/jetbot_office_nav_${ROS_DOMAIN_ID}.lock"
exec 9>"$LOCK"
flock -n 9 || { echo "Office Nav2 is already running on domain $ROS_DOMAIN_ID" >&2; exit 1; }

python3 "$REPO/nav2_factory/scan_mask.py" >"/tmp/jetbot_office_nav_scan_${ROS_DOMAIN_ID}.log" 2>&1 &
scan_pid=$!
cleanup() {
  kill -TERM "$scan_pid" 2>/dev/null || true
  wait "$scan_pid" 2>/dev/null || true
}
trap cleanup EXIT INT TERM

for _ in $(seq 1 100); do
  if timeout 5 ros2 topic echo /scan --once >/dev/null 2>&1; then
    break
  fi
  sleep 0.2
done

echo "$scan_pid" >"/tmp/jetbot_office_nav_scan_${ROS_DOMAIN_ID}.pid"
setsid ros2 launch "$REPO/nav2_office/launch/nav_office.launch.py" \
  params_file:="$PARAMS" map_file:="$MAP" &
nav_pid=$!
printf '%s\n' "$nav_pid" >"/tmp/jetbot_office_nav_${ROS_DOMAIN_ID}.pid"
wait "$nav_pid"
