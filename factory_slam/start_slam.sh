#!/bin/bash
# Start online_async slam_toolbox on the factory scan with the factory parameter file.
set -e
source /home/admin/factory_slam/common.sh
single_instance slam

PARAMS="$FACTORY_SLAM_DIR/config/slam_toolbox_factory.yaml"
# Fail fast if the parameter file and the launcher disagree about the robot base frame.
python3 - "$PARAMS" "$FACTORY_BASE_FRAME" <<'PY'
import sys, yaml
params = yaml.safe_load(open(sys.argv[1]))
base = params['slam_toolbox']['ros__parameters']['base_frame']
if base != sys.argv[2]:
    raise SystemExit(f'base_frame mismatch: config={base!r} FACTORY_BASE_FRAME={sys.argv[2]!r}')
print(f'base_frame={base} matches FACTORY_BASE_FRAME')
PY

python3 "$FACTORY_SLAM_DIR/wait_ready.py" scan
exec ros2 launch slam_toolbox online_async_launch.py \
  slam_params_file:="$PARAMS" use_sim_time:=true
