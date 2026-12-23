#!/bin/bash
# Start the Nav2 stack for the factory scene (plan A baseline; also provides the
# global planner + AMCL that plan B/hybrid and the eval orchestration rely on).
#
# Mutual exclusion: slam_toolbox must NOT run at the same time (both own map->odom).
# The launcher stays in the foreground (exec) like the factory_slam launchers;
# background it with nohup ... & when automating (eval/run_episode.py does that).
set -e
source /home/admin/factory_slam/common.sh
single_instance nav

if pgrep -u admin -f 'slam_toolbox' >/dev/null; then
  echo 'slam_toolbox is running; stop it first (bash /home/admin/factory_slam/stop_all.sh).' >&2
  exit 1
fi

NAV_REPO="${NAV_REPO:-/home/admin/jetbot-isaac-nav}"
PARAMS="${NAV_PARAMS:-$NAV_REPO/nav2_factory/config/nav2_params.yaml}"
MAP="${NAV_MAP:-$NAV_REPO/factory_slam/maps/factory_map_nav.yaml}"

python3 "$NAV_REPO/factory_slam/wait_ready.py" scan

exec ros2 launch "$NAV_REPO/nav2_factory/launch/nav_factory.launch.py" \
  params_file:="$PARAMS" map_file:="$MAP"
