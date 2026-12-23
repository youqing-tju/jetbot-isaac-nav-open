#!/bin/bash
# 复现前检查：系统 / GPU / 磁盘 / Isaac / 数据
set -u
source "$(dirname "$0")/env.sh"
echo "== 仓库:        $JETBOT_REPO"
echo "== Isaac:       $JETBOT_ISAAC"
echo "== GRScenes:    $JETBOT_GRSCENES"
echo "== 资产:        $JETBOT_ASSETS"
echo "== 数据缓存:    $JETBOT_DATA_HOME"
echo

fail=0
if [[ -r /etc/os-release ]]; then
  . /etc/os-release
  echo "系统: $PRETTY_NAME"
  [[ "$VERSION_ID" == "22.04" ]] || { echo "  [警告] 推荐 Ubuntu 22.04"; }
else
  echo "[错误] 无法读取 /etc/os-release"; fail=1
fi

if command -v nvidia-smi >/dev/null; then
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
else
  echo "[错误] 未找到 nvidia-smi"; fail=1
fi

echo
echo "磁盘剩余："
df -h "$JETBOT_BASE" 2>/dev/null | tail -1 || true
df -h /home 2>/dev/null | tail -1 || true

[[ -x "$JETBOT_ISAAC/isaac-sim.sh" ]] && echo "[OK] Isaac Sim: $JETBOT_ISAAC" || { echo "[缺失] Isaac Sim（见 02_prepare_isaac.sh）"; fail=1; }
[[ -d "$JETBOT_GRSCENES" ]] && echo "[OK] GRScenes 数据" || { echo "[缺失] GRScenes 数据（见 03_fetch_grscenes.sh）"; fail=1; }
[[ -d /opt/ros/humble ]] && echo "[OK] ROS 2 Humble" || { echo "[缺失] ROS 2 Humble（见 01_install_ros2.sh）"; fail=1; }
[[ -d "$JETBOT_ASSETS/Assets/Isaac/4.5/Isaac/Robots/Jetbot" ]] && echo "[OK] JetBot 资产" || { echo "[缺失] JetBot 资产（见 02_prepare_isaac.sh）"; fail=1; }

exit $fail
