#!/usr/bin/env bash
set -eo pipefail

REPO="${JETBOT_REPO:-$(cd "$(dirname "$0")/../.." && pwd)}"
OUT="${1:?Usage: run_slam_campaign.sh OUTPUT [dynamic|masked]}"
MODE="${2:-dynamic}"
ABC_SUITE="${ABC_SUITE:-$REPO/office_nav/configs/fusion/office_abc_tasks.json}"
ABC_MODEL="${ABC_MODEL:?Set ABC_MODEL to the accepted PPO ZIP}"
ABC_SCENE="${ABC_SCENE:?Set ABC_SCENE to c_office_rgbd_v2.usd}"
ABC_ISAAC="${ABC_ISAAC:-/opt/jetbot/isaacsim}"
ABC_ISAAC_PYTHON="${ABC_ISAAC_PYTHON:-$ABC_ISAAC/python.sh}"
ABC_ROS_WS="${ABC_ROS_WS:-/home/admin/jetbot-isaac-nav/ros2_ws/install/setup.bash}"
ROS_DOMAIN_ID="${ABC_DOMAIN:-161}"
export ROS_DOMAIN_ID ROS_LOCALHOST_ONLY=1 RMW_IMPLEMENTATION=rmw_fastrtps_cpp
export JETBOT_REPO="$REPO" JETBOT_ISAAC="$ABC_ISAAC" JETBOT_RGBD_SCENE="$ABC_SCENE"
export PYTHONUTF8=1 OMNI_KIT_ALLOW_ROOT=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

source /opt/ros/humble/setup.bash
source "$ABC_ROS_WS"
set -u
export PYTHONPATH="$REPO:/opt/ros/humble/lib/python3.10/site-packages:/opt/ros/humble/local/lib/python3.10/dist-packages"

mkdir -p "$OUT"
scan_pid=""
tf_pid=""
slam_pid=""
runtime_pid=""

cleanup() {
  [[ -z "$runtime_pid" ]] || kill -TERM "$runtime_pid" 2>/dev/null || true
  ROS_DOMAIN_ID="$ROS_DOMAIN_ID" bash "$REPO/office_slam/stop_slam.sh" >/dev/null 2>&1 || true
  [[ -z "$scan_pid" ]] || kill -TERM "$scan_pid" 2>/dev/null || true
  [[ -z "$tf_pid" ]] || kill -TERM "$tf_pid" 2>/dev/null || true
  wait 2>/dev/null || true
}
trap cleanup EXIT INT TERM

ros2 run pointcloud_to_laserscan pointcloud_to_laserscan_node --ros-args \
  -r cloud_in:=/point_cloud -r scan:=/scan \
  -p min_height:=-0.05 -p max_height:=0.05 -p range_min:=0.05 -p range_max:=30.0 \
  -p scan_time:=0.1 -p skip_empty_clouds:=true -p use_sim_time:=true \
  >"$OUT/scan.log" 2>&1 &
scan_pid=$!
ros2 run tf2_ros static_transform_publisher \
  --x 0 --y 0 --z 0.30 --roll 0 --pitch 0 --yaw 0 \
  --frame-id base_link --child-frame-id lidar_link >"$OUT/tf.log" 2>&1 &
tf_pid=$!

"$ABC_ISAAC_PYTHON" -u "$REPO/rgbd_stage/run_randomized_office.py" \
  --suite "$ABC_SUITE" --model "$ABC_MODEL" --goal-mode guided \
  --task-id OFFICE-REVIEW-WEST-NORTH --record --out "$OUT/run" >"$OUT/run.log" 2>&1 &
runtime_pid=$!

for _ in $(seq 1 180); do
  if timeout 3 ros2 topic list 2>/dev/null | grep -q '^/scan$'; then
    break
  fi
  kill -0 "$runtime_pid" 2>/dev/null || { wait "$runtime_pid"; exit 1; }
  sleep 1
done

if [[ "$MODE" == "masked" ]]; then
  python3 - "$ABC_SUITE" "$OUT/cart-bounds.json" <<'PY'
import json
import sys
from pathlib import Path

suite = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
task = next(item for item in suite["tasks"] if item["id"] == "OFFICE-REVIEW-WEST-NORTH")
cart = task["cart"]
half_x = cart["size"][0] / 2.0
half_y = cart["size"][1] / 2.0
points = [cart["park_xy"], cart["block_xy"], cart["exit_xy"]]
bounds = [
    min(point[0] for point in points) - half_x,
    min(point[1] for point in points) - half_y,
    max(point[0] for point in points) + half_x,
    max(point[1] for point in points) + half_y,
]
Path(sys.argv[2]).write_text(json.dumps({"cart_swept_xy_bounds": bounds}, indent=2) + "\n")
PY
  export SLAM_CART_BOUNDS="$OUT/cart-bounds.json"
  export SLAM_PARAMS="$REPO/office_slam/config/slam_toolbox_office_masked.yaml"
  export SLAM_SCAN_TOPIC=/scan_slam
else
  export SLAM_PARAMS="$REPO/office_slam/config/slam_toolbox_office_raw.yaml"
  export SLAM_SCAN_TOPIC=/scan
fi

bash "$REPO/office_slam/start_slam.sh" >"$OUT/slam.log" 2>&1 &
slam_pid=$!
wait "$runtime_pid"
runtime_pid=""
sleep 3
python3 "$REPO/office_slam/save_map.py" --out "$OUT/map" >"$OUT/map-save.log" 2>&1
ROS_DOMAIN_ID="$ROS_DOMAIN_ID" bash "$REPO/office_slam/stop_slam.sh" >/dev/null 2>&1 || true
slam_pid=""
