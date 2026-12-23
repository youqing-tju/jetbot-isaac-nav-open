#!/usr/bin/env bash
set -eo pipefail

REPO="${JETBOT_REPO:-$(cd "$(dirname "$0")/../.." && pwd)}"
OUT="${1:?Usage: run_abc_campaign.sh OUTPUT [all|A|B|C|C-final|video]}"
MODE="${2:-all}"
RESUME="${RESUME:-0}"
ABC_SUITE="${ABC_SUITE:-$REPO/office_nav/configs/fusion/office_abc_tasks.json}"
ABC_MODEL="${ABC_MODEL:?Set ABC_MODEL to the accepted PPO ZIP}"
ABC_SCENE="${ABC_SCENE:?Set ABC_SCENE to c_office_rgbd_v2.usd}"
ABC_ISAAC="${ABC_ISAAC:-/opt/jetbot/isaacsim}"
ABC_ISAAC_PYTHON="${ABC_ISAAC_PYTHON:-$ABC_ISAAC/python.sh}"
ABC_ROS_WS="${ABC_ROS_WS:-/home/admin/jetbot-isaac-nav/ros2_ws/install/setup.bash}"
ROS_DOMAIN_ID="${ABC_DOMAIN:-151}"
export ROS_DOMAIN_ID ROS_LOCALHOST_ONLY=1 RMW_IMPLEMENTATION=rmw_fastrtps_cpp
export JETBOT_REPO="$REPO" JETBOT_ISAAC="$ABC_ISAAC" JETBOT_RGBD_SCENE="$ABC_SCENE"
export PYTHONUTF8=1 OMNI_KIT_ALLOW_ROOT=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

source /opt/ros/humble/setup.bash
source "$ABC_ROS_WS"
set -u
export PYTHONPATH="$REPO:/opt/ros/humble/lib/python3.10/site-packages:/opt/ros/humble/local/lib/python3.10/dist-packages"

expected_model="a2a9b9b0a7c44d8f22f96165d64034db3f342f4adda348cba667bfb3660c03d7"
actual_model=$(sha256sum "$ABC_MODEL" | awk '{print $1}')
[[ "$actual_model" == "$expected_model" ]] || { echo "Unexpected PPO checkpoint $actual_model" >&2; exit 1; }

mkdir -p "$OUT"
scan_pid=""
tf_pid=""
nav_pid=""
runtime_pid=""

stop_pid() {
  local pid="$1"
  [[ -z "$pid" ]] || kill -TERM "$pid" 2>/dev/null || true
}

cleanup() {
  stop_pid "$runtime_pid"
  if [[ -n "$nav_pid" ]]; then
    ROS_DOMAIN_ID="$ROS_DOMAIN_ID" bash "$REPO/nav2_office/stop_nav.sh" >/dev/null 2>&1 || true
  fi
  stop_pid "$scan_pid"
  stop_pid "$tf_pid"
  wait 2>/dev/null || true
}
trap cleanup EXIT INT TERM

start_sensors() {
  ros2 run pointcloud_to_laserscan pointcloud_to_laserscan_node --ros-args \
    -r cloud_in:=/point_cloud -r scan:=/scan \
    -p min_height:=-0.05 -p max_height:=0.05 -p range_min:=0.05 -p range_max:=30.0 \
    -p scan_time:=0.1 -p skip_empty_clouds:=true -p use_sim_time:=true \
    >"$OUT/scan-$ROS_DOMAIN_ID.log" 2>&1 &
  scan_pid=$!
  ros2 run tf2_ros static_transform_publisher \
    --x 0 --y 0 --z 0.30 --roll 0 --pitch 0 --yaw 0 \
    --frame-id base_link --child-frame-id lidar_link \
    >"$OUT/tf-$ROS_DOMAIN_ID.log" 2>&1 &
  tf_pid=$!
}

stop_sensors() {
  stop_pid "$scan_pid"
  stop_pid "$tf_pid"
  wait "$scan_pid" 2>/dev/null || true
  wait "$tf_pid" 2>/dev/null || true
  scan_pid=""
  tf_pid=""
}

run_nav2_mode() {
  local controller_mode="$1"
  local run_name="$2"
  shift 2
  local run_dir="$OUT/$run_name"
  if (( ROS_DOMAIN_ID >= 220 )); then ROS_DOMAIN_ID=40; fi
  ROS_DOMAIN_ID=$((ROS_DOMAIN_ID + 1))
  export ROS_DOMAIN_ID
  start_sensors
  "$ABC_ISAAC_PYTHON" -u "$REPO/rgbd_stage/run_nav2_office.py" \
    --suite "$ABC_SUITE" --mode "$controller_mode" --model "$ABC_MODEL" \
    --out "$run_dir" "$@" >"$OUT/$run_name.log" 2>&1 &
  runtime_pid=$!
  for _ in $(seq 1 180); do
    if timeout 3 ros2 topic list 2>/dev/null | grep -q '^/scan$'; then
      break
    fi
    kill -0 "$runtime_pid" 2>/dev/null || { wait "$runtime_pid"; return 1; }
    sleep 1
  done
  bash "$REPO/nav2_office/start_nav.sh" >"$OUT/nav2-$run_name.log" 2>&1 &
  nav_pid=$!
  local status=0
  wait "$runtime_pid" || status=$?
  runtime_pid=""
  ROS_DOMAIN_ID="$ROS_DOMAIN_ID" bash "$REPO/nav2_office/stop_nav.sh" >/dev/null 2>&1 || true
  nav_pid=""
  stop_sensors
  return "$status"
}

run_ppo_mode() {
  local run_name="$1"
  local goal_mode="$2"
  shift 2
  local run_dir="$OUT/$run_name"
  if (( ROS_DOMAIN_ID >= 220 )); then ROS_DOMAIN_ID=40; fi
  ROS_DOMAIN_ID=$((ROS_DOMAIN_ID + 1))
  export ROS_DOMAIN_ID
  "$ABC_ISAAC_PYTHON" -u "$REPO/rgbd_stage/run_randomized_office.py" \
    --suite "$ABC_SUITE" --model "$ABC_MODEL" --goal-mode "$goal_mode" \
    --out "$run_dir" "$@" >"$OUT/$run_name.log" 2>&1
}

task_ids() {
  python3 - "$ABC_SUITE" <<'PY'
import json
import sys
from pathlib import Path

suite = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
for task in suite["tasks"]:
    print(task["id"])
PY
}

merge_mode() {
  local mode="$1"
  python3 - "$OUT" "$mode" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
mode = sys.argv[2]
episodes = []
for path in sorted(root.glob(f"{mode}-OFFICE-*/result.json")):
    episodes.extend(json.loads(path.read_text(encoding="utf-8"))["episodes"])
if not episodes:
    raise SystemExit(f"No completed episodes for mode {mode}")
payload = {"mode": mode, "episodes": episodes}
(root / f"{mode}.json").write_text(
    json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8",
)
PY
}

episode_done() {
  [[ -f "$OUT/$1/result.json" ]]
}

record_error() {
  local run_name="$1"
  local controller_mode="$2"
  python3 - "$OUT" "$run_name" "$controller_mode" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
run_name, mode = sys.argv[2:]
out = root / run_name
out.mkdir(parents=True, exist_ok=True)
payload = {
    "mode": mode,
    "episodes": [{
        "task_id": (
            run_name[len("C-final-"):] if run_name.startswith("C-final-")
            else run_name.split("-", 1)[-1]
        ),
        "outcome": "error",
        "simulation_s": 0.0,
        "terminal": {"error": "simulator process failed before result.json was written"},
    }],
}
(out / "result.json").write_text(
    json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8",
)
PY
}

case "$MODE" in
  all)
    for task_id in $(task_ids); do
      if [[ "$RESUME" != "1" ]] || ! episode_done "A-$task_id"; then
        run_nav2_mode A "A-$task_id" --task-id "$task_id" || record_error "A-$task_id" A
      fi
      if [[ "$RESUME" != "1" ]] || ! episode_done "B-$task_id"; then
        run_nav2_mode B "B-$task_id" --task-id "$task_id" || record_error "B-$task_id" B
      fi
      if [[ "$RESUME" != "1" ]] || ! episode_done "C-$task_id"; then
        run_ppo_mode "C-$task_id" guided --task-id "$task_id" || record_error "C-$task_id" C
      fi
      if [[ "$RESUME" != "1" ]] || ! episode_done "C-final-$task_id"; then
        run_ppo_mode "C-final-$task_id" final --task-id "$task_id" || record_error "C-final-$task_id" C-final
      fi
    done
    merge_mode A
    merge_mode B
    merge_mode C
    merge_mode C-final
    ;;
  A|B)
    for task_id in $(task_ids); do
      if [[ "$RESUME" != "1" ]] || ! episode_done "$MODE-$task_id"; then
        run_nav2_mode "$MODE" "$MODE-$task_id" --task-id "$task_id" || record_error "$MODE-$task_id" "$MODE"
      fi
    done
    merge_mode "$MODE"
    ;;
  C|C-final)
    if [[ "$MODE" == "C" ]]; then
      for task_id in $(task_ids); do
        if [[ "$RESUME" != "1" ]] || ! episode_done "C-$task_id"; then
          run_ppo_mode "C-$task_id" guided --task-id "$task_id" || record_error "C-$task_id" C
        fi
      done
      merge_mode C
    else
      for task_id in $(task_ids); do
        if [[ "$RESUME" != "1" ]] || ! episode_done "C-final-$task_id"; then
          run_ppo_mode "C-final-$task_id" final --task-id "$task_id" || record_error "C-final-$task_id" C-final
        fi
      done
      merge_mode C-final
    fi
    ;;
  video)
    run_nav2_mode A video-A --task-id OFFICE-REVIEW-WEST-NORTH --record
    run_nav2_mode B video-B --task-id OFFICE-REVIEW-WEST-NORTH --record
    run_ppo_mode video-C guided --task-id OFFICE-REVIEW-WEST-NORTH --record
    run_ppo_mode video-C-final final --task-id OFFICE-REVIEW-WEST-NORTH --record
    ;;
  *)
    echo "Unknown mode $MODE" >&2
    exit 2
    ;;
esac
