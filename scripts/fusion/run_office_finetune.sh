#!/usr/bin/env bash
set -eo pipefail

repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
export JETBOT_REPO="$repo"
export JETBOT_ISAAC="${JETBOT_ISAAC:-/opt/jetbot/isaacsim}"
export JETBOT_RGBD_SCENE="${JETBOT_RGBD_SCENE:-$repo/scene/c_office_rgbd_v2.usd}"
export JETBOT_GRSCENES="${JETBOT_GRSCENES:-/opt/jetbot/GRScenes/commercial_scenes}"
export MDL_SYSTEM_PATH="$JETBOT_ISAAC/kit/mdl/core:$JETBOT_ISAAC/kit/mdl/core/Ue4:$JETBOT_GRSCENES/Materials${MDL_SYSTEM_PATH:+:$MDL_SYSTEM_PATH}"
export XDG_DATA_HOME="${JETBOT_DATA_HOME:-/home/admin/jetbot-data}/data"
export XDG_CACHE_HOME="${JETBOT_DATA_HOME:-/home/admin/jetbot-data}/cache"
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-73}"
export ROS_LOCALHOST_ONLY=1
export RMW_IMPLEMENTATION="${RMW_IMPLEMENTATION:-rmw_fastrtps_cpp}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export PYTHONUTF8=1
source /opt/ros/humble/setup.bash

lock="${JETBOT_OFFICE_LOCK:-/tmp/jetbot_rgbd_scene.lock}"
exec 9>"$lock"
flock -n 9 || { echo "Another RGB-D Office instance is running" >&2; exit 1; }
cd "$repo"
exec "$JETBOT_ISAAC/python.sh" "$repo/rgbd_stage/run_office_finetune.py" "$@"
