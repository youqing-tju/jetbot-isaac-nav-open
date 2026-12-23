#!/bin/bash
# 启动隔离的 Isaac Sim 4.5 + ROS 2 bridge，加载候选 C 环境（GRScenes 办公场景）。
#
#   bash scripts/office/start_sim.sh                 # 有窗口
#   C_HEADLESS=1 bash scripts/office/start_sim.sh    # 无窗口（批量/省显存）
#
# 隔离点：
#   * Isaac Sim 用 /opt/jetbot/isaacsim 的独立副本，不碰 ~/isaacsim / ~/IsaacLab
#   * 场景与模型只用 /opt/jetbot/GRScenes、/opt/jetbot/assets
#   * ROS_DOMAIN_ID=43（无人机不用 ROS，且与 B 环境 42 分开）
#   * 用户缓存写 /home/admin/jetbot-data，不污染无人机配置
set -e
if [[ $(id -u) -eq 0 ]]; then exec runuser -u admin -- bash "$0" "$@"; fi
export XDG_RUNTIME_DIR=/run/user/1000
export PXR_WORK_THREAD_LIMIT=8
source "$(dirname "$0")/common.sh"
REPO="$JETBOT_REPO"
ISAAC="${JETBOT_ISAAC:-/opt/jetbot/isaacsim}"
LOCK=/tmp/jetbot_c_office.lock

exec 9>"$LOCK"
flock -n 9 || { echo "C 环境已有一个实例在运行（$LOCK）" >&2; exit 1; }

# 桌面会话环境（有窗口模式需要 DISPLAY / XAUTHORITY）
export DISPLAY="${DISPLAY:-:1}"
if [[ -z "${XAUTHORITY:-}" ]]; then
  XAUTHORITY=$(find /tmp -maxdepth 1 -name 'xauth_*' -user "$(id -un)" -printf '%T@ %p\n' 2>/dev/null | sort -nr | head -1 | cut -d' ' -f2-)
  export XAUTHORITY
fi

if [[ -f /opt/ros/humble/setup.bash ]]; then
  source /opt/ros/humble/setup.bash
else
  echo "WARN: /opt/ros/humble/setup.bash 不存在，ROS 2 bridge 可能无法发布话题" >&2
fi

export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-43}"
export ROS_LOCALHOST_ONLY="${ROS_LOCALHOST_ONLY:-0}"
export RMW_IMPLEMENTATION="${RMW_IMPLEMENTATION:-rmw_fastrtps_cpp}"

# GRScenes 的 MDL 材质需要显式搜索路径；否则模型在但材质全灰/报错
GR_MATS="${JETBOT_GRSCENES:-/opt/jetbot/GRScenes/commercial_scenes}/Materials"
MDL_DIRS="$ISAAC/kit/mdl/core:$ISAAC/kit/mdl/core/Ue4:$GR_MATS"
if [[ -n "${MDL_SYSTEM_PATH:-}" ]]; then
  export MDL_SYSTEM_PATH="$MDL_DIRS:$MDL_SYSTEM_PATH"
else
  export MDL_SYSTEM_PATH="$MDL_DIRS"
fi

# 独立缓存，避免与无人机共用 ~/.local/share/ov / ~/.nvidia-omniverse 下的运行状态
export XDG_DATA_HOME="${JETBOT_DATA_HOME:-/home/admin/jetbot-data}/data"
export XDG_CACHE_HOME="${JETBOT_DATA_HOME:-/home/admin/jetbot-data}/cache"

# 默认加载轻量场景（约 52 s/11 GB）；要看全量场景用 C_SCENE=.../c_office_v1.usd
export C_SCENE="${C_SCENE:-$JETBOT_REPO/office_nav/scenes/office_controlled.usda}"
export C_OBSTACLE_CTL="${C_OBSTACLE_CTL:-/tmp/jetbot_c_obstacle_ctl.json}"
# 清掉上一次会话残留的控制文件，避免启动时就跳到“堵路/复位”状态
rm -f "$C_OBSTACLE_CTL"

ARGS=()
if [[ "${C_HEADLESS:-0}" == "1" ]]; then
  ARGS+=(--no-window)
fi
cd "$ISAAC"
exec ./isaac-sim.sh --enable isaacsim.ros2.bridge "${ARGS[@]}" \
  --exec "$JETBOT_REPO/office_nav/simulation/load_scene.py"
