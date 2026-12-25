#!/bin/bash
# Prerequisite check: system / GPU / disk / Isaac / data
set -u
source "$(dirname "$0")/env.sh"
echo "== Repository:        $JETBOT_REPO"
echo "== Isaac:       $JETBOT_ISAAC"
echo "== GRScenes:    $JETBOT_GRSCENES"
echo "== Assets:        $JETBOT_ASSETS"
echo "== Data cache:    $JETBOT_DATA_HOME"
echo

fail=0
if [[ -r /etc/os-release ]]; then
  . /etc/os-release
  echo "System: $PRETTY_NAME"
  [[ "$VERSION_ID" == "22.04" ]] || { echo "  [WARN] Ubuntu 22.04 recommended"; }
else
  echo "[ERROR] Cannot read /etc/os-release"; fail=1
fi

if command -v nvidia-smi >/dev/null; then
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
else
  echo "[ERROR] nvidia-smi not found"; fail=1
fi

echo
echo "Remaining disk space:"
df -h "$JETBOT_BASE" 2>/dev/null | tail -1 || true
df -h /home 2>/dev/null | tail -1 || true

[[ -x "$JETBOT_ISAAC/isaac-sim.sh" ]] && echo "[OK] Isaac Sim: $JETBOT_ISAAC" || { echo "[MISSING] Isaac Sim (see 02_prepare_isaac.sh)"; fail=1; }
[[ -d "$JETBOT_GRSCENES" ]] && echo "[OK] GRScenes data" || { echo "[MISSING] GRScenes data (see 03_fetch_grscenes.sh)"; fail=1; }
[[ -d /opt/ros/humble ]] && echo "[OK] ROS 2 Humble" || { echo "[MISSING] ROS 2 Humble (see 01_install_ros2.sh)"; fail=1; }
[[ -d "$JETBOT_ASSETS/Assets/Isaac/4.5/Isaac/Robots/Jetbot" ]] && echo "[OK] JetBot assets" || { echo "[MISSING] JetBot assets (see 02_prepare_isaac.sh)"; fail=1; }

exit $fail
