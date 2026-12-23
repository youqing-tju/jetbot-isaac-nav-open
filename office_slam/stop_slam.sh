#!/usr/bin/env bash
set -eo pipefail

ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-43}"
if [[ -f "/tmp/jetbot_office_slam_${ROS_DOMAIN_ID}.pid" ]]; then
  pid=$(cat "/tmp/jetbot_office_slam_${ROS_DOMAIN_ID}.pid")
  kill -TERM -- "-$pid" 2>/dev/null || kill -TERM "$pid" 2>/dev/null || true
  rm -f "/tmp/jetbot_office_slam_${ROS_DOMAIN_ID}.pid"
fi
