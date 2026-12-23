#!/bin/bash
# Run T0 smoke tests and two recorded T1 attempts in one serial Isaac session.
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

BATCH="${1:-}"
if [[ -z "$BATCH" ]]; then
  BATCH="$(date -u +office_video_%Y%m%dT%H%M%SZ)"
fi
OUT="$JETBOT_OFFICE_DATA/video_delivery/$BATCH"
STAGE="${CAMPAIGN_STAGE:-full}"
T1_TAG="${T1_TAG:-take01}"
if [[ "$STAGE" == full && -e "$OUT/runs" ]]; then
  echo "Batch already has runs; refusing to reuse full tag: $OUT" >&2
  exit 1
fi
if [[ "$STAGE" == t1 && ! -d "$OUT/runs" ]]; then
  echo "T1-only stage requires an existing batch runs directory: $OUT" >&2
  exit 1
fi
mkdir -p "$OUT/runs" "$OUT/source"
SIM_LOG="$OUT/source/isaac_$STAGE.log"
SENSOR_LOG="$OUT/source/sensors_$STAGE.log"

source /opt/ros/humble/setup.bash
source "$JETBOT_OFFICE_DATA/ros_install/setup.bash"

setsid env C_HEADLESS=1 OFFICE_VIDEO_ENABLE=1 bash "$REPO/scripts/office/start_sim.sh" >"$SIM_LOG" 2>&1 &
SIM_PID=$!
setsid env bash "$REPO/scripts/office/start_sensors.sh" >"$SENSOR_LOG" 2>&1 &
SENSOR_PID=$!
printf '%s\n' "$SIM_PID" >"$OUT/source/isaac.pid"
printf '%s\n' "$SENSOR_PID" >"$OUT/source/sensors.pid"
for spec in "$SIM_PID:isaac" "$SENSOR_PID:sensors"; do
  pid=${spec%%:*}; name=${spec##*:}
  awk '{print "pid=" $1 " comm=" $2 " start_ticks=" $22}' "/proc/$pid/stat" >"$OUT/source/$name.process.txt" 2>/dev/null || true
done

cleanup() {
  if [[ -x "$REPO/scripts/office/stop.sh" ]]; then
    bash "$REPO/scripts/office/stop.sh" >"$OUT/source/stop.log" 2>&1 || true
  fi
  kill -TERM -- "-$SIM_PID" "-$SENSOR_PID" 2>/dev/null || true
  sleep 2
  kill -KILL -- "-$SIM_PID" "-$SENSOR_PID" 2>/dev/null || true
}
trap cleanup EXIT INT TERM

for _ in $(seq 1 180); do
  grep -q 'C_READY' "$SIM_LOG" && grep -q 'C_PLAYING' "$SIM_LOG" && break
  if ! kill -0 "$SIM_PID" 2>/dev/null; then
    echo 'Isaac exited before C_READY' >&2; tail -80 "$SIM_LOG" >&2; exit 1
  fi
  sleep 2
done
grep -q 'C_READY:.*missing=\[\]' "$SIM_LOG" || { echo 'C_READY missing prims' >&2; tail -80 "$SIM_LOG" >&2; exit 1; }
grep -q 'C_PLAYING' "$SIM_LOG" || { echo 'C_PLAYING timeout' >&2; tail -80 "$SIM_LOG" >&2; exit 1; }
if grep -q 'PhysX error' "$SIM_LOG"; then
  echo 'PhysX error detected; lane cannot produce delivery data' >&2; exit 1
fi

for topic in /clock /odom /point_cloud /scan /tf; do
  timeout 20 ros2 topic echo "$topic" --once >"$OUT/source/${STAGE}_topic_${topic#/}.txt" 2>&1 \
    || { echo "topic probe failed: $topic" >&2; exit 1; }
done
timeout 12 ros2 run tf2_ros tf2_echo base_link lidar_link >"$OUT/source/${STAGE}_tf_lidar.txt" 2>&1 || true
grep -q '0.300' "$OUT/source/${STAGE}_tf_lidar.txt" \
  || { echo 'base_link->lidar_link TF probe failed' >&2; exit 1; }

run_one() {
  local run_id=$1 model=$2 task=$3 record=$4
  local run_dir="$OUT/runs/$run_id" log="$OUT/source/$run_id.stdout.log"
  echo "RUN $run_id model=$model task=$task record=$record" | tee -a "$OUT/source/campaign.log"
  if [[ "$record" == yes ]]; then
    bash "$REPO/scripts/office/record_video.sh" --run-id "$run_id" --model "$model" --out "$run_dir" --tasks "$task" >"$log" 2>&1
  else
    bash "$REPO/scripts/office/evaluate_isaac.sh" --run-id "$run_id" --model "$model" --out "$run_dir" --tasks "$task" >"$log" 2>&1
  fi
  local rc=$?
  printf '%s\n' "$rc" >"$OUT/source/$run_id.exit_code"
  if [[ -d "$run_dir" ]]; then cp "$log" "$run_dir/stdout.log"; fi
  echo "END $run_id rc=$rc" | tee -a "$OUT/source/campaign.log"
}

if [[ "$STAGE" == full ]]; then
  run_one f1_t0_smoke "$JETBOT_OFFICE_DATA/release_1109/ppo_f1.zip" T0-01 no
  run_one f4_t0_smoke "$JETBOT_OFFICE_DATA/release_1109/ppo_f4.zip" T0-01 no
fi
run_one "f1_t1_$T1_TAG" "$JETBOT_OFFICE_DATA/release_1109/ppo_f1.zip" T1-01 yes
run_one "f4_t1_$T1_TAG" "$JETBOT_OFFICE_DATA/release_1109/ppo_f4.zip" T1-01 yes

if ! python3 "$REPO/scripts/office/assemble_video_delivery.py" \
  --batch "$OUT" \
  --single "$OUT/runs/f1_t1_$T1_TAG" \
  --four "$OUT/runs/f4_t1_$T1_TAG" \
  --full-source four >"$OUT/source/assemble.log" 2>&1; then
  echo 'delivery assembly failed; see source/assemble.log' >&2
  exit 1
fi
printf '%s\n' "$OUT"
