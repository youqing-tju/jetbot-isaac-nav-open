#!/bin/bash
set -e
if [[ $(id -u) -eq 0 ]]; then exec runuser -u admin -- bash "$0" "$@"; fi
source "$(dirname "$0")/common.sh"
exec 9>"$JETBOT_OFFICE_DATA/runtime_v2/sensors.lock"
flock -n 9 || { echo 'Office sensors are already running'; exit 1; }
scan_pid='';tf_pid=''
cleanup(){ trap - INT TERM EXIT; [[ -z "$scan_pid" ]] || kill -TERM -- "-$scan_pid" 2>/dev/null || true; [[ -z "$tf_pid" ]] || kill -TERM -- "-$tf_pid" 2>/dev/null || true; wait 2>/dev/null || true; }
trap cleanup INT TERM EXIT
setsid bash "$JETBOT_REPO/scripts/office/start_scan.sh" & scan_pid=$!
setsid bash "$JETBOT_REPO/scripts/office/start_tf.sh" & tf_pid=$!
wait "$scan_pid"
