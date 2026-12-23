#!/bin/bash
# Start Isaac Sim 4.5 with the ROS 2 bridge on the factory SLAM scene and auto-play it.
set -e
source /home/admin/factory_slam/common.sh
single_instance isaac
# 单实例保护改为"按实例"（2026-10-11）：上面的 flock 已保证同一个
# FACTORY_INSTANCE 不会被重复启动；原来的全局 pgrep 守卫会让第二条并行链直接
# 起不来（实测 lane1 报 'Isaac Sim is already running'），已移除。
# 并行时务必给每个实例不同的 ROS_DOMAIN_ID / FACTORY_INSTANCE，否则 DDS 会串台。
if [[ ! -f "$FACTORY_SLAM_SCENE" ]]; then
  echo "Scene $FACTORY_SLAM_SCENE not found; run prepare_scene.py first." >&2
  exit 1
fi
desktop_environment
cd /home/admin/isaacsim
# 无窗口模式：批量实验用 FACTORY_ISAAC_HEADLESS=1 省显存；
# 只有录演示/路演需要看画面时才用窗口模式。
# 依据：窗口模式单台 1.2~3.9 GB，4 台峰值 15.1/16.4 GB 并触发
#   "PhysX error: GPU solveInternalConstraints fail to launch kernel!!"
#   —— 物理求解器静默损坏：车照动、话题照发，但数据是垃圾。
# 并行时务必给每个实例不同的 ROS_DOMAIN_ID / FACTORY_INSTANCE，否则 DDS 会串台。
ISAAC_ARGS=()
if [[ "${FACTORY_ISAAC_HEADLESS:-0}" == "1" ]]; then
  ISAAC_ARGS+=(--no-window)
fi
exec ./isaac-sim.sh --enable isaacsim.ros2.bridge "${ISAAC_ARGS[@]}" \
  --exec "$FACTORY_SLAM_DIR/load_factory.py"
