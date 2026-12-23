#!/usr/bin/env bash
# 地图覆盖范围与 TF 新鲜度检查
source /opt/ros/humble/setup.bash
timeout 5 ros2 topic echo --once /map_metadata | grep -E "width|height|resolution|position" 
