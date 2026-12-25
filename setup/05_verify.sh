#!/bin/bash
# Launch lightweight scene headlessly once, check ROS topics, then exit.
set -uo pipefail
source "$(dirname "$0")/env.sh"
cd "$JETBOT_REPO"
LOG=/tmp/jetbot_verify_$$.log

echo "== Start lightweight scene (about 52 s)"
C_HEADLESS=1 bash scenes/start_c_office.sh >"$LOG" 2>&1 &
PID=$!
for _ in $(seq 1 120); do
  grep -q 'C_READY' "$LOG" && break
  kill -0 "$PID" 2>/dev/null || { echo "Launch failed"; tail -30 "$LOG"; exit 1; }
  sleep 2
done
if ! grep -q 'C_READY' "$LOG"; then
  echo "Timeout waiting for C_READY"; tail -30 "$LOG"; kill "$PID" 2>/dev/null; exit 1
fi
grep -E 'C_CAMERA|C_READY|C_PLAYING' "$LOG" | tail -3

echo "== ROS acceptance"
# shellcheck disable=SC1091
source /opt/ros/humble/setup.bash
bash scenes/check_c_env.sh

echo "== Stop"
kill "$PID" 2>/dev/null || true
pkill -f "${JETBOT_ISAAC}/kit/kit" 2>/dev/null || true
echo "Verification complete; log: $LOG"
