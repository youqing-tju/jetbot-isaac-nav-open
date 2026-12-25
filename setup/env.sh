#!/bin/bash
# Shared reproduction variables. Override with export before running, e.g.:
#   export JETBOT_BASE=/data/jetbot
_here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export JETBOT_REPO="${JETBOT_REPO:-$(cd "$_here/.." && pwd)}"
export JETBOT_BASE="${JETBOT_BASE:-/opt/jetbot}"
export JETBOT_ISAAC="${JETBOT_ISAAC:-$JETBOT_BASE/isaacsim}"
export JETBOT_GRSCENES="${JETBOT_GRSCENES:-$JETBOT_BASE/GRScenes/commercial_scenes}"
export JETBOT_ASSETS="${JETBOT_ASSETS:-$JETBOT_BASE/assets}"
export JETBOT_DATA_HOME="${JETBOT_DATA_HOME:-/home/admin/jetbot-data}"
export JETBOT_SCENE_ID="${JETBOT_SCENE_ID:-MWF4WLIKTIFZIAABAAAAAEA8}"
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-43}"
export RMW_IMPLEMENTATION="${RMW_IMPLEMENTATION:-rmw_fastrtps_cpp}"
