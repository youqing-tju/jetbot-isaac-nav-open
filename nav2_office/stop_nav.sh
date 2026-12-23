#!/usr/bin/env bash
set -euo pipefail

ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-43}"
for file in "/tmp/jetbot_office_nav_scan_${ROS_DOMAIN_ID}.pid"; do
  if [[ -f "$file" ]]; then
    pid=$(cat "$file")
    kill -TERM "$pid" 2>/dev/null || true
    rm -f "$file"
  fi
done

if [[ -f "/tmp/jetbot_office_nav_${ROS_DOMAIN_ID}.pid" ]]; then
  pid=$(cat "/tmp/jetbot_office_nav_${ROS_DOMAIN_ID}.pid")
  kill -TERM -- "-$pid" 2>/dev/null || kill -TERM "$pid" 2>/dev/null || true
  rm -f "/tmp/jetbot_office_nav_${ROS_DOMAIN_ID}.pid"
fi
