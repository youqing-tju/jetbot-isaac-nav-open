#!/bin/bash
# Stop the whole factory SLAM chain recorded by the launchers (see stop_chain.py).
set -e
source /home/admin/factory_slam/common.sh
python3 "$FACTORY_SLAM_DIR/stop_chain.py"
