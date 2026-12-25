#!/usr/bin/env bash
# Check map coverage and TF freshness
source /opt/ros/humble/setup.bash
timeout 5 ros2 topic echo --once /map_metadata | grep -E "width|height|resolution|position" 
