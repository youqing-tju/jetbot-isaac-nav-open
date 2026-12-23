#!/bin/bash
# Stop the Nav2 stack (and optionally method nodes) recorded by the launchers.
set -e
source /home/admin/factory_slam/common.sh
NAV_REPO="${NAV_REPO:-/home/admin/jetbot-isaac-nav}"
python3 "$NAV_REPO/nav2_factory/stop_nav.py" "$@"
