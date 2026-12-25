#!/bin/bash
# Start isolated Isaac Sim 4.5 + ROS 2 bridge, load candidate C environment (GRScenes office).
#
#    bash scripts/office/start_sim.sh                 # windowed
#    C_HEADLESS=1 bash scripts/office/start_sim.sh    # headless (batch/VRAM saving)
#
# Isolation:
#    * Independent Isaac Sim copy at /opt/jetbot/isaacsim, no changes to ~/isaacsim / ~/IsaacLab
#    * Scene/models only under /opt/jetbot/GRScenes and /opt/jetbot/assets
#    * ROS_DOMAIN_ID=43 (separate from environment B's 42)
#    * User cache under /home/admin/jetbot-data, isolated from other configurations
set -e
if [[ $(id -u) -eq 0 ]]; then exec runuser -u admin -- bash "$0" "$@"; fi
export XDG_RUNTIME_DIR=/run/user/1000
export PXR_WORK_THREAD_LIMIT=8
source "$(dirname "$0")/common.sh"
REPO="$JETBOT_REPO"
ISAAC="${JETBOT_ISAAC:-/opt/jetbot/isaacsim}"
LOCK=/tmp/jetbot_c_office.lock

exec 9>"$LOCK"
flock -n 9 || { echo "Environment C instance already running ($LOCK)" >&2; exit 1; }

# Desktop session environment (windowed mode requires DISPLAY / XAUTHORITY)
export DISPLAY="${DISPLAY:-:1}"
if [[ -z "${XAUTHORITY:-}" ]]; then
  XAUTHORITY=$(find /tmp -maxdepth 1 -name 'xauth_*' -user "$(id -un)" -printf '%T@ %p\n' 2>/dev/null | sort -nr | head -1 | cut -d' ' -f2-)
  export XAUTHORITY
fi

if [[ -f /opt/ros/humble/setup.bash ]]; then
  source /opt/ros/humble/setup.bash
else
  echo "WARN: /opt/ros/humble/setup.bash not found; ROS 2 bridge may fail to publish topics" >&2
fi

export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-43}"
export ROS_LOCALHOST_ONLY="${ROS_LOCALHOST_ONLY:-0}"
export RMW_IMPLEMENTATION="${RMW_IMPLEMENTATION:-rmw_fastrtps_cpp}"

# GRScenes MDL materials require explicit search path, otherwise models appear gray or cause errors.
GR_MATS="${JETBOT_GRSCENES:-/opt/jetbot/GRScenes/commercial_scenes}/Materials"
MDL_DIRS="$ISAAC/kit/mdl/core:$ISAAC/kit/mdl/core/Ue4:$GR_MATS"
if [[ -n "${MDL_SYSTEM_PATH:-}" ]]; then
  export MDL_SYSTEM_PATH="$MDL_DIRS:$MDL_SYSTEM_PATH"
else
  export MDL_SYSTEM_PATH="$MDL_DIRS"
fi

# Independent cache avoids sharing runtime state under ~/.local/share/ov / ~/.nvidia-omniverse with other setups.
export XDG_DATA_HOME="${JETBOT_DATA_HOME:-/home/admin/jetbot-data}/data"
export XDG_CACHE_HOME="${JETBOT_DATA_HOME:-/home/admin/jetbot-data}/cache"

# Default lightweight scene (~52 s/11 GB); use C_SCENE=.../c_office_v1.usd for full scene.
export C_SCENE="${C_SCENE:-$JETBOT_REPO/office_nav/scenes/office_controlled.usda}"
export C_OBSTACLE_CTL="${C_OBSTACLE_CTL:-/tmp/jetbot_c_obstacle_ctl.json}"
# Remove stale control file from previous session to avoid immediately entering blocked/reset state.
rm -f "$C_OBSTACLE_CTL"

ARGS=()
if [[ "${C_HEADLESS:-0}" == "1" ]]; then
  ARGS+=(--no-window)
fi
cd "$ISAAC"
exec ./isaac-sim.sh --enable isaacsim.ros2.bridge "${ARGS[@]}" \
  --exec "$JETBOT_REPO/office_nav/simulation/load_scene.py"
