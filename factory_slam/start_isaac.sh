#!/bin/bash
# Start Isaac Sim 4.5 with the ROS 2 bridge on the factory SLAM scene and auto-play it.
set -e
source /home/admin/factory_slam/common.sh
single_instance isaac
# Single-instance guard is now per-instance (2026-10-11): flock above ensures the same
# FACTORY_INSTANCE cannot be started twice; the original global pgrep guard prevented the second
# parallel pipeline from starting (lane1 reported 'Isaac Sim is already running'); it was removed.
# Always assign distinct ROS_DOMAIN_ID / FACTORY_INSTANCE values for parallel instances to avoid DDS cross-talk.
if [[ ! -f "$FACTORY_SLAM_SCENE" ]]; then
  echo "Scene $FACTORY_SLAM_SCENE not found; run prepare_scene.py first." >&2
  exit 1
fi
desktop_environment
cd /home/admin/isaacsim
# Headless mode: use FACTORY_ISAAC_HEADLESS=1 for batch experiments to reduce VRAM;
# use windowed mode only when recording or presenting.
# Evidence: one windowed instance used 1.2-3.9 GB, four peaked at 15.1/16.4 GB and triggered
#   "PhysX error: GPU solveInternalConstraints fail to launch kernel!!"
#  -- silently corrupted physics: robot moves and topics publish, but data is invalid.
# Always assign distinct ROS_DOMAIN_ID / FACTORY_INSTANCE values for parallel instances to avoid DDS cross-talk.
ISAAC_ARGS=()
if [[ "${FACTORY_ISAAC_HEADLESS:-0}" == "1" ]]; then
  ISAAC_ARGS+=(--no-window)
fi
exec ./isaac-sim.sh --enable isaacsim.ros2.bridge "${ISAAC_ARGS[@]}" \
  --exec "$FACTORY_SLAM_DIR/load_factory.py"
