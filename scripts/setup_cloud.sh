#!/usr/bin/env bash
# 无影云电脑一次性环境安装（已按真实镜像校准：Ubuntu 22.04 + Isaac Sim 4.5 位于
# /home/admin/isaacsim，JetBot 本地资产在 /home/admin/isaacsim_assets）。
# 用法: sudo bash scripts/setup_cloud.sh   （ROS2 部分需要 root）
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ISAAC_PY=/home/admin/isaacsim/python.sh

echo "=== [1/6] ROS2 Humble（清华镜像源）==="
if [ ! -f /opt/ros/humble/setup.bash ]; then
  apt-get update
  apt-get install -y curl gnupg lsb-release software-properties-common
  curl -sSL https://raw.githubusercontent.com/ros/rosdistro/master/ros.key \
    -o /usr/share/keyrings/ros-archive-keyring.gpg || \
  curl -sSL https://mirrors.tuna.tsinghua.edu.cn/rosdistro/ros.key \
    -o /usr/share/keyrings/ros-archive-keyring.gpg
  echo "deb [arch=$(dpkg --print-architecture) signed-by=/usr/share/keyrings/ros-archive-keyring.gpg] \
    https://mirrors.tuna.tsinghua.edu.cn/ros2/ubuntu jammy main" \
    > /etc/apt/sources.list.d/ros2.list
  apt-get update
  DEBIAN_FRONTEND=noninteractive apt-get install -y \
    ros-humble-ros-base \
    ros-humble-navigation2 ros-humble-nav2-bringup \
    ros-humble-slam-toolbox \
    ros-humble-rviz2 ros-humble-nav2-map-server \
    ros-humble-teleop-twist-keyboard \
    python3-colcon-common-extensions python3-pip
else
  echo "ROS2 Humble 已安装，跳过。"
fi

echo "=== [2/6] Python 依赖（系统 Python 3.10, ROS2/部署侧）==="
pip3 install -i https://pypi.tuna.tsinghua.edu.cn/simple -r "$REPO_ROOT/requirements-cloud.txt"

echo "=== [3/6] Python 依赖（Isaac Sim 自带 python, 训练侧）==="
# train.py / evaluate.py 跑在 Isaac Sim 的 python 里，SB3/torch/gymnasium 必须装进去
"$ISAAC_PY" -m pip install -i https://pypi.tuna.tsinghua.edu.cn/simple \
  stable-baselines3 gymnasium tensorboard

echo "=== [4/6] 构建 ros2_ws ==="
# ROS2 的 setup.bash 引用了未定义变量，与本脚本的 set -u 冲突，临时松绑
set +u
source /opt/ros/humble/setup.bash
set -u
cd "$REPO_ROOT/ros2_ws"
colcon build --symlink-install

echo "=== [5/6] 环境变量写入 bashrc ==="
for RC in /root/.bashrc /home/admin/.bashrc; do
  MARK="# >>> jetbot-isaac-nav >>>"
  if ! grep -q "$MARK" "$RC" 2>/dev/null; then
    cat >> "$RC" <<EOF
$MARK
source /opt/ros/humble/setup.bash
[ -f $REPO_ROOT/ros2_ws/install/setup.bash ] && source $REPO_ROOT/ros2_ws/install/setup.bash
export ROS_DOMAIN_ID=42
export ROS_LOCALHOST_ONLY=1
# <<< jetbot-isaac-nav <<<
EOF
  fi
done

echo "=== [6/6] 自检 ==="
ros2 pkg list | grep -q nav2_bringup && echo "Nav2 OK"
ros2 pkg list | grep -q slam_toolbox && echo "slam_toolbox OK"
"$ISAAC_PY" -c "import stable_baselines3; print('SB3 in IsaacSim python OK')" 2>/dev/null \
  || echo "!! Isaac Sim python 里 SB3 未就绪"

echo ""
echo "完成。启动仿真（先 source ROS2：4.5 的 kit python 也是 3.10，rclpy 直接用系统的）:"
echo "  source /opt/ros/humble/setup.bash"
echo "  $ISAAC_PY $REPO_ROOT/isaacsim_ext/run_sim.py --scene room"
