#!/bin/bash
# ROS-side acceptance for candidate C: topics, frequency, clock, TF, odometry.
#   bash scenes/check_c_env.sh
set +u
source /opt/ros/humble/setup.bash
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-43}"
export RMW_IMPLEMENTATION="${RMW_IMPLEMENTATION:-rmw_fastrtps_cpp}"

echo "== ROS_DOMAIN_ID=$ROS_DOMAIN_ID"
echo "== topics"
ros2 topic list | sort | tee /tmp/c_topics.txt
echo
for t in /clock /odom /point_cloud /cmd_vel; do
  if grep -qx "$t" /tmp/c_topics.txt; then
    printf '== %s\n' "$t"
    timeout 12 ros2 topic hz "$t" 2>&1 | grep -m1 'average rate' || echo "  (no message within timeout)"
  else
    echo "== $t  MISSING"
  fi
done
echo
echo "== /clock once"
timeout 8 ros2 topic echo /clock --once 2>&1 | head -6 || true
echo
echo "== /odom once (pose)"
timeout 8 ros2 topic echo /odom --once --field pose.pose.position 2>&1 | head -6 || true
echo
echo "== TF frames"
timeout 12 ros2 run tf2_tools view_frames 2>&1 | tail -4 || true
[ -f frames.pdf ] && echo "frames.pdf: $(pwd)/frames.pdf"
echo "DONE"
