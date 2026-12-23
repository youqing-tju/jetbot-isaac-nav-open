#!/bin/bash
set -e
source /home/admin/jetbot_slam/common.sh
single_instance isaac
if pgrep -u admin -f '^.*kit/kit .*isaacsim.exp.full.kit' >/dev/null; then
  echo 'Isaac Sim is already running. Close it before using this launcher.' >&2
  exit 1
fi
desktop_environment
cd /home/admin/isaacsim
exec ./isaac-sim.sh --enable isaacsim.ros2.bridge --exec /home/admin/jetbot_slam/load_jetbot.py
