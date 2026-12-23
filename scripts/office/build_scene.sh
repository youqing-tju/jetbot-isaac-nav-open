#!/bin/bash
set -e
if [[ $(id -u) -eq 0 ]]; then exec runuser -u admin -- bash "$0" "$@"; fi
source "$(dirname "$0")/common.sh"
export PXR_WORK_THREAD_LIMIT=4
bash "$JETBOT_REPO/scenes/run_pxr.sh" "$JETBOT_REPO/office_nav/simulation/build_scene.py"
bash "$JETBOT_REPO/scenes/run_pxr.sh" "$JETBOT_REPO/office_nav/simulation/calibrate_scene.py"
