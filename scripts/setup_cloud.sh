#!/usr/bin/env bash
# One-time cloud PC setup (calibrated against actual image: Ubuntu 22.04 + Isaac Sim 4.5 under
#  /home/admin/isaacsim, local JetBot assets at /home/admin/isaacsim_assets).
# Usage: sudo bash scripts/setup_cloud.sh (ROS2 installation requires root)
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ISAAC_PY=/home/admin/isaacsim/python.sh

echo "=== [1/6] ROS2 Humble (Tsinghua mirror)==="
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
  echo "ROS2 Humble already installed; skipping."
fi

echo "=== [2/6] Python dependencies (system Python 3.10, ROS2/deployment) ==="
pip3 install -i https://pypi.tuna.tsinghua.edu.cn/simple -r "$REPO_ROOT/requirements-cloud.txt"

echo "=== [3/6] Python dependencies (Isaac Sim bundled Python, training) ==="
# train.py / evaluate.py run within Isaac Sim Python; install SB3/torch/gymnasium there.
"$ISAAC_PY" -m pip install -i https://pypi.tuna.tsinghua.edu.cn/simple \
  stable-baselines3 gymnasium tensorboard

echo "=== [4/6] Build ros2_ws ==="
# ROS2 setup.bash references undefined variables, incompatible with set -u; temporarily disable.
set +u
source /opt/ros/humble/setup.bash
set -u
cd "$REPO_ROOT/ros2_ws"
colcon build --symlink-install

echo "=== [5/6] Write environment variables to bashrc ==="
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

echo "=== [6/6] Self-check ==="
ros2 pkg list | grep -q nav2_bringup && echo "Nav2 OK"
ros2 pkg list | grep -q slam_toolbox && echo "slam_toolbox OK"
"$ISAAC_PY" -c "import stable_baselines3; print('SB3 in IsaacSim python OK')" 2>/dev/null \
  || echo "!! SB3 not ready in Isaac Sim Python"

echo ""
echo "Completed. Start simulation (source ROS2 first: 4.5 kit Python is also 3.10 and uses system rclpy):"
echo "  source /opt/ros/humble/setup.bash"
echo "  $ISAAC_PY $REPO_ROOT/isaacsim_ext/run_sim.py --scene room"
