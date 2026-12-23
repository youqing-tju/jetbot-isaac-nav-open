#!/bin/bash
# Batch driver wrapper: source the ROS environment, then run the python driver.
set -e
source /home/admin/factory_slam/common.sh
export NAV_REPO="${NAV_REPO:-/home/admin/jetbot-isaac-nav}"
cd "$NAV_REPO"
exec python3 "$NAV_REPO/eval/run_batch.py" "$@"
