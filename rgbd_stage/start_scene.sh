#!/bin/bash
# Start Isaac Sim 4.5 with the aligned RGB-D Office scene.
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="${JETBOT_REPO:-$(cd "$HERE/.." && pwd)}"
ISAAC="${JETBOT_ISAAC:-/opt/jetbot/isaacsim}"
LOCK=/tmp/jetbot_rgbd_scene.lock

exec 9>"$LOCK"
flock -n 9 || { echo "An RGB-D scene instance is already running ($LOCK)" >&2; exit 1; }

export DISPLAY="${DISPLAY:-:1}"
if [[ -z "${XAUTHORITY:-}" ]]; then
  XAUTHORITY=$(find /tmp -maxdepth 1 -name 'xauth_*' -user "$(id -un)" -printf '%T@ %p\n' 2>/dev/null | sort -nr | head -1 | cut -d' ' -f2-)
  export XAUTHORITY
fi

source /opt/ros/humble/setup.bash
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-43}"
export ROS_LOCALHOST_ONLY="${ROS_LOCALHOST_ONLY:-0}"
export RMW_IMPLEMENTATION="${RMW_IMPLEMENTATION:-rmw_fastrtps_cpp}"
export JETBOT_REPO="$REPO"
export JETBOT_RGBD_SCENE="${JETBOT_RGBD_SCENE:-$REPO/scene/c_office_rgbd_v2.usd}"
export JETBOT_GRSCENES="${JETBOT_GRSCENES:-/opt/jetbot/GRScenes/commercial_scenes}"
GR_MATS="$JETBOT_GRSCENES/Materials"
MDL_DIRS="$ISAAC/kit/mdl/core:$ISAAC/kit/mdl/core/Ue4:$GR_MATS"
export MDL_SYSTEM_PATH="$MDL_DIRS${MDL_SYSTEM_PATH:+:$MDL_SYSTEM_PATH}"
export XDG_DATA_HOME="${JETBOT_DATA_HOME:-/home/admin/jetbot-data}/data"
export XDG_CACHE_HOME="${JETBOT_DATA_HOME:-/home/admin/jetbot-data}/cache"

EXEC_SCRIPT="$HERE/boot_scene.py"
if [[ "${1:-}" == "--exec-only" ]]; then
  [[ -n "${2:-}" ]] || { echo "Usage: start_scene.sh --exec-only <script.py>" >&2; exit 2; }
  EXEC_SCRIPT="$HERE/$2"
fi

ARGS=()
[[ "${C_HEADLESS:-0}" == "1" ]] && ARGS+=(--no-window)
cd "$ISAAC"
exec ./isaac-sim.sh --enable isaacsim.ros2.bridge "${ARGS[@]}" \
  --exec "$EXEC_SCRIPT"
