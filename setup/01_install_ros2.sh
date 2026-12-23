#!/bin/bash
# 安装 ROS 2 Humble + Nav2 + SLAM Toolbox（Ubuntu 22.04）
set -euo pipefail
. /etc/os-release
if [[ "${VERSION_ID:-}" != "22.04" ]]; then
  echo "需要 Ubuntu 22.04（当前 ${PRETTY_NAME:-unknown}）"; exit 1
fi

sudo apt-get update
sudo apt-get install -y curl gnupg lsb-release ca-certificates

export GNUPGHOME="$(mktemp -d)"
trap 'rm -rf "$GNUPGHOME"' EXIT

# ROS 官方 key（先用 http，失败再 GitHub raw）
curl -fsSL http://packages.ros.org/ros.key -o /tmp/ros.key \
  || curl -fsSL https://raw.githubusercontent.com/ros/rosdistro/master/ros.key -o /tmp/ros.key
gpg --batch --import /tmp/ros.key
# 旧 key 可能过期，用 keyserver 刷新有效期
gpg --keyserver hkp://keyserver.ubuntu.com --recv-keys \
  C1CF6E31E6BADE8868B172B4F42ED6FBAB17C654 || \
  echo "警告: keyserver 不可达，继续使用下载的 key（可能因过期导致 apt 校验失败）"
gpg --export C1CF6E31E6BADE8868B172B4F42ED6FBAB17C654 > /tmp/ros-keyring.gpg
sudo install -m 0644 /tmp/ros-keyring.gpg /usr/share/keyrings/ros-archive-keyring.gpg

echo "deb [arch=amd64 signed-by=/usr/share/keyrings/ros-archive-keyring.gpg] https://mirrors.aliyun.com/ros2/ubuntu jammy main" \
  | sudo tee /etc/apt/sources.list.d/ros2.list >/dev/null
sudo apt-get update

sudo apt-get install -y --no-install-recommends \
  ros-humble-desktop ros-humble-navigation2 ros-humble-nav2-bringup \
  ros-humble-slam-toolbox ros-humble-tf2-tools ros-humble-xacro \
  ros-humble-joint-state-publisher ros-humble-robot-state-publisher \
  ros-humble-teleop-twist-keyboard ros-humble-rmw-fastrtps-cpp \
  ros-humble-laser-geometry ros-humble-pcl-conversions \
  python3-colcon-common-extensions python3-rosdep python3-vcstool \
  python3.10-venv build-essential cmake git libpcl-dev

echo "ROS 2 Humble 安装完成：source /opt/ros/humble/setup.bash"
