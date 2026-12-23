#!/bin/bash
# Record one static full-route run and a frozen dynamic full-route comparison.
set -o pipefail
if [[ $(id -u) -eq 0 ]]; then exec runuser -u admin -- bash "$0" "$@"; fi

REPO="$(cd "$(dirname "$0")/../.." && pwd)"
export JETBOT_REPO="$REPO"
export JETBOT_OFFICE_DATA="${JETBOT_OFFICE_DATA:-$REPO/runs/office}"
export JETBOT_ISAAC="${JETBOT_ISAAC:-/home/admin/isaacsim}"
export JETBOT_ASSETS="${JETBOT_ASSETS:-/home/admin/isaacsim_assets}"
export JETBOT_GRSCENES="${JETBOT_GRSCENES:-$JETBOT_OFFICE_DATA/GRScenes/commercial_scenes}"
export JETBOT_DATA_HOME="${JETBOT_DATA_HOME:-$JETBOT_OFFICE_DATA/data_home}"
export PYTHONPATH="$JETBOT_OFFICE_DATA/pydeps:$REPO${PYTHONPATH:+:$PYTHONPATH}"
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-43}" ROS_LOCALHOST_ONLY=0 RMW_IMPLEMENTATION=rmw_fastrtps_cpp
export OFFICE_VIDEO_CONTROL="$JETBOT_OFFICE_DATA/runtime_v2/video_control.json"
export OFFICE_VIDEO_STATUS="$JETBOT_OFFICE_DATA/runtime_v2/video_status.json"
export C_SCENE="$REPO/office_nav/scenes/office_controlled.usda"
export OFFICE_VIDEO_ENABLE=1

BATCH="${1:-office_full_route_$(date -u +%Y%m%dT%H%M%SZ)}"
OUT="$JETBOT_OFFICE_DATA/video_delivery/$BATCH"
TASK_CONFIG="$REPO/office_nav/configs/full_route_tasks.json"
if [[ -e "$OUT/runs" ]]; then
  echo "Batch already has runs; refusing to overwrite: $OUT" >&2
  exit 1
fi
mkdir -p "$OUT/runs" "$OUT/source"
cp "$TASK_CONFIG" "$OUT/source/full_route_tasks.json"
sha256sum "$TASK_CONFIG" "$REPO/office_tasks/tasks.csv" "$REPO/office_tasks/office.yaml" \
  "$REPO/scenes/c_office_config.json" "$REPO/office_nav/scenes/office_controlled.usda" \
  "$JETBOT_OFFICE_DATA/release_1109/ppo_f1.zip" "$JETBOT_OFFICE_DATA/release_1109/ppo_f4.zip" \
  > "$OUT/source/input_hashes.txt"

SIM_LOG="$OUT/source/isaac_full_route.log"
SENSOR_LOG="$OUT/source/sensors_full_route.log"
source /opt/ros/humble/setup.bash
source "$JETBOT_OFFICE_DATA/ros_install/setup.bash"

setsid env C_HEADLESS=1 bash "$REPO/scripts/office/start_sim.sh" >"$SIM_LOG" 2>&1 &
SIM_PID=$!
setsid bash "$REPO/scripts/office/start_sensors.sh" >"$SENSOR_LOG" 2>&1 &
SENSOR_PID=$!
printf '%s\n' "$SIM_PID" >"$OUT/source/isaac.pid"
printf '%s\n' "$SENSOR_PID" >"$OUT/source/sensors.pid"
for spec in "$SIM_PID:isaac" "$SENSOR_PID:sensors"; do
  pid=${spec%%:*}; name=${spec##*:}
  awk '{print "pid=" $1 " comm=" $2 " start_ticks=" $22}' "/proc/$pid/stat" >"$OUT/source/$name.process.txt" 2>/dev/null || true
done

cleanup() {
  bash "$REPO/scripts/office/stop.sh" >"$OUT/source/stop.log" 2>&1 || true
  kill -TERM -- "-$SIM_PID" "-$SENSOR_PID" 2>/dev/null || true
  sleep 2
  kill -KILL -- "-$SIM_PID" "-$SENSOR_PID" 2>/dev/null || true
}
trap cleanup EXIT INT TERM

for _ in $(seq 1 180); do
  grep -q 'C_READY' "$SIM_LOG" && grep -q 'C_PLAYING' "$SIM_LOG" && break
  kill -0 "$SIM_PID" 2>/dev/null || { tail -100 "$SIM_LOG" >&2; exit 1; }
  sleep 2
done
grep -q 'C_READY:.*missing=\[\]' "$SIM_LOG" || { tail -100 "$SIM_LOG" >&2; exit 1; }
grep -q 'C_PLAYING' "$SIM_LOG" || { tail -100 "$SIM_LOG" >&2; exit 1; }
grep -q 'PhysX error' "$SIM_LOG" && { echo 'PhysX error detected' >&2; exit 1; }

for topic in /clock /odom /point_cloud /scan /tf; do
  timeout 20 ros2 topic echo "$topic" --once >"$OUT/source/full_route_topic_${topic#/}.txt" 2>&1 \
    || { echo "topic probe failed: $topic" >&2; exit 1; }
done
timeout 12 ros2 run tf2_ros tf2_echo base_link lidar_link >"$OUT/source/full_route_tf_lidar.txt" 2>&1 || true
grep -q '0.300' "$OUT/source/full_route_tf_lidar.txt" || { echo 'TF probe failed' >&2; exit 1; }

run_recorded() {
  local run_id=$1 model=$2 task=$3
  shift 3
  local run_dir="$OUT/runs/$run_id" log="$OUT/source/$run_id.stdout.log"
  echo "RUN $run_id model=$model task=$task extra=$*" | tee -a "$OUT/source/campaign.log"
  bash "$REPO/scripts/office/record_video.sh" --run-id "$run_id" --model "$model" \
    --out "$run_dir" --tasks "$task" "$@" >"$log" 2>&1
  local rc=$?
  printf '%s\n' "$rc" >"$OUT/source/$run_id.exit_code"
  cp "$log" "$run_dir/stdout.log" 2>/dev/null || true
  echo "END $run_id rc=$rc" | tee -a "$OUT/source/campaign.log"
}

run_recorded full_route_static_f1 "$JETBOT_OFFICE_DATA/release_1109/ppo_f1.zip" T0-01
run_recorded full_route_dynamic_f1_take01 "$JETBOT_OFFICE_DATA/release_1109/ppo_f1.zip" FULL-DYN-01 \
  --task-config "$TASK_CONFIG"
run_recorded full_route_dynamic_f4_take01 "$JETBOT_OFFICE_DATA/release_1109/ppo_f4.zip" FULL-DYN-01 \
  --task-config "$TASK_CONFIG"

if ! python3 "$REPO/scripts/office/assemble_full_route_delivery.py" \
  --batch "$OUT" \
  --static "$OUT/runs/full_route_static_f1" \
  --dynamic-single "$OUT/runs/full_route_dynamic_f1_take01" \
  --dynamic-four "$OUT/runs/full_route_dynamic_f4_take01" \
  --task-config "$TASK_CONFIG" >"$OUT/source/assemble.log" 2>&1; then
  echo 'full-route delivery assembly failed; see source/assemble.log' >&2
  exit 1
fi
printf '%s\n' "$OUT"
