#!/bin/bash
# Source this file from Office operational entries.
set -e
export JETBOT_REPO="${JETBOT_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
if [[ -z "${JETBOT_OFFICE_DATA:-}" ]]; then
  if [[ -d /home/admin/jetbot-student3 ]]; then
    export JETBOT_OFFICE_DATA=/home/admin/jetbot-student3
  else
    export JETBOT_OFFICE_DATA="$JETBOT_REPO/runs/office"
  fi
fi
if [[ -n "${JETBOT_OFFICE_PYTHON:-}" ]]; then
  PYTHON="$JETBOT_OFFICE_PYTHON"
elif [[ -x /home/admin/jetbot-student3-venv/bin/python ]]; then
  PYTHON=/home/admin/jetbot-student3-venv/bin/python
else
  PYTHON=python3
fi
export PYTHONPATH="$JETBOT_REPO${PYTHONPATH:+:$PYTHONPATH}"
export JETBOT_ISAAC="${JETBOT_ISAAC:-/opt/jetbot/isaacsim}"
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-43}" ROS_LOCALHOST_ONLY="${ROS_LOCALHOST_ONLY:-0}"
export RMW_IMPLEMENTATION="${RMW_IMPLEMENTATION:-rmw_fastrtps_cpp}"
mkdir -p "$JETBOT_OFFICE_DATA/runtime_v2"
export OFFICE_VIDEO_CONTROL="${OFFICE_VIDEO_CONTROL:-$JETBOT_OFFICE_DATA/runtime_v2/video_control.json}"
export OFFICE_VIDEO_STATUS="${OFFICE_VIDEO_STATUS:-$JETBOT_OFFICE_DATA/runtime_v2/video_status.json}"
cd "$JETBOT_REPO"
