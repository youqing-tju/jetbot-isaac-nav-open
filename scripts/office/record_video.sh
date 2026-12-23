#!/bin/bash
# Run the existing evaluator with Isaac-internal recording enabled.
set -e
if [[ $(id -u) -eq 0 ]]; then exec runuser -u admin -- bash "$0" "$@"; fi
source "$(dirname "$0")/common.sh"
source /opt/ros/humble/setup.bash
export OFFICE_VIDEO_ENABLE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
exec "$PYTHON" -m office_nav.evaluation.evaluate_isaac --record "$@"
