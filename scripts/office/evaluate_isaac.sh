#!/bin/bash
set -e
if [[ $(id -u) -eq 0 ]]; then exec runuser -u admin -- bash "$0" "$@"; fi
source "$(dirname "$0")/common.sh"
source /opt/ros/humble/setup.bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
exec 9>"$JETBOT_OFFICE_DATA/runtime_v2/policy.lock"
flock -n 9 || { echo 'An Office policy task is already running'; exit 1; }
exec "$PYTHON" -m office_nav.evaluation.evaluate_isaac "$@"
