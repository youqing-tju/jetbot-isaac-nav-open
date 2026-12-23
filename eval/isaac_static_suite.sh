#!/bin/bash
# 单轮 Isaac 导航跑批（自包含版，2026-10-12 从 /tmp 收进仓库）
#
#   usage: isaac_static_suite.sh <A|B|C> <run_idx> [horizon] [lane] [mode]
#          mode = static(默认) | dyn
#
# 特性（都是踩坑换来的，别删）：
#   * 每 lane 独立 ROS_DOMAIN_ID / FACTORY_INSTANCE / FACTORY_LOCK_DIR
#   * PhysX 硬体检：grep -c "PhysX error" 非 0 -> 重启本 lane（显存 OOM 会静默产出垃圾数据）
#   * nav 就绪 gate：等 navigate_to_pose action server + map->base_link TF（否则 goal 被拒，
#     会被误记成"1 秒的失败轮"）
#   * H2 监督器：运行中出现 "Transform data too old" -> 判楔死 -> 重启 nav 重跑该轮
#   * 录制：planner 期间 touch $DEMO_DIR/rec.on，结束后删除并等 rec.done；
#     轮次成功(reached_0.35)才把 gif/mp4 保留成交付名，失败即删
#   * 每轮无论成败都留 CSV + summary + nav 记录
set +u
PLAN="$1"; IDX="$2"; HORIZON="${3:-0.8}"; LANE="${4:-0}"; MODE="${5:-static}"
GOAL_X=7.2; GOAL_Y=2.3; TOL=0.35
TAG="${PLAN}_${MODE}_r${IDX}"
REPO=/home/admin/jetbot-isaac-nav
T=/tmp/lane${LANE}
DEMO_DIR="${FACTORY_DEMO_DIR:-$T/demo}"
mkdir -p "$T" "$DEMO_DIR"
cd "$REPO"
source /home/admin/factory_slam/common.sh
export ROS_DOMAIN_ID=$LANE
export FACTORY_INSTANCE=$LANE
export FACTORY_LOCK_DIR=$T/cache
export FASTDDS_BUILTIN_TRANSPORTS=UDPv4
export FACTORY_ISAAC_HEADLESS="${FACTORY_ISAAC_HEADLESS:-1}"
MOVE=0; [ "$MODE" = "dyn" ] && MOVE=1
echo "=== [$TAG lane$LANE domain$LANE mode=$MODE] $(date +%H:%M:%S) start ==="

stop_chain() {
  bash nav2_factory/stop_nav.sh >/dev/null 2>&1
  bash /home/admin/factory_slam/stop_all.sh >/dev/null 2>&1
  for p in $(pgrep -f "scan_mas[k]"); do kill $p 2>/dev/null; done
  sleep 2
}

start_isaac_lane() {
  setsid nohup env ROS_DOMAIN_ID=$LANE FACTORY_INSTANCE=$LANE FACTORY_LOCK_DIR=$T/cache \
    FACTORY_ISAAC_HEADLESS=$FACTORY_ISAAC_HEADLESS \
    FACTORY_MOVE_OBSTACLE=$MOVE \
    FACTORY_DEMO_DIR=$DEMO_DIR FACTORY_DEMO_TAG="$TAG" \
    FACTORY_SLAM_SCENE=/home/admin/factory_slam/factory_slam_2_odomfix.usd \
    bash /home/admin/factory_slam/start_isaac.sh > $T/isaac.log 2>&1 </dev/null &
  for i in $(seq 1 90); do grep -q FACTORY_SLAM_READY $T/isaac.log 2>/dev/null && break; sleep 3; done
}

check_physx() {           # $1=1 -> 允许重启一次
  local allow_retry="${1:-0}"
  local px; px=$(grep -c "PhysX error" $T/isaac.log 2>/dev/null); px=${px:-0}; px=${px//[^0-9]/}
  if [ "$px" != "0" ]; then
    echo "[$TAG] PhysX_ERROR=$px"
    [ "$allow_retry" = "1" ] || return 1
    stop_chain; start_isaac_lane
    px=$(grep -c "PhysX error" $T/isaac.log 2>/dev/null); px=${px:-0}; px=${px//[^0-9]/}
    [ "$px" = "0" ] || { echo "[$TAG] PhysX still bad -> lane unusable"; return 1; }
  fi
  return 0
}

start_scan_chain() {
  setsid nohup env ROS_DOMAIN_ID=$LANE bash /home/admin/factory_slam/start_scan.sh > $T/scan.log 2>&1 </dev/null &
  sleep 8
  ROS_DOMAIN_ID=$LANE python3 /home/admin/factory_slam/wait_ready.py scan >/dev/null || return 1
  setsid nohup env ROS_DOMAIN_ID=$LANE bash -c "source /home/admin/factory_slam/common.sh; export ROS_DOMAIN_ID=$LANE; python3 $REPO/nav2_factory/scan_mask.py" > $T/mask.log 2>&1 </dev/null &
  sleep 3
  return 0
}

start_nav_fresh() {
  bash nav2_factory/stop_nav.sh >/dev/null 2>&1
  sleep 2
  setsid nohup env ROS_DOMAIN_ID=$LANE FACTORY_INSTANCE=$LANE FACTORY_LOCK_DIR=$T/cache \
    bash nav2_factory/start_nav.sh > $T/nav.log 2>&1 </dev/null &
  sleep 18
  ROS_DOMAIN_ID=$LANE python3 $REPO/eval/tf_jiggle.py >/dev/null 2>&1
  ROS_DOMAIN_ID=$LANE python3 $REPO/eval/truth_initial_pose.py > $T/initpose.log 2>&1
  ROS_DOMAIN_ID=$LANE python3 $REPO/eval/tf_jiggle.py >/dev/null 2>&1
  ROS_DOMAIN_ID=$LANE timeout 200 python3 $REPO/eval/wait_nav_ready.py --timeout 180 > $T/navready.log 2>&1
}

# ---- 起链 ----
stop_chain
start_isaac_lane
grep -q FACTORY_SLAM_READY $T/isaac.log || { echo "[$TAG] isaac_not_ready"; exit 2; }
check_physx 1 || exit 3
if [ "$MODE" = "static" ]; then
  grep -q 'moving_obstacle=static' $T/isaac.log || { echo "[$TAG] obstacle_not_static"; exit 4; }
else
  grep -q 'moving_obstacle=moving' $T/isaac.log || { echo "[$TAG] obstacle_not_moving"; exit 4; }
fi
start_scan_chain || { echo "[$TAG] scan_not_ready"; exit 5; }

if [ "$PLAN" = "A" ] || [ "$PLAN" = "B" ]; then
  start_nav_fresh || echo "[$TAG] WARN nav_readycheck_failed"
fi

case "$PLAN" in
  A) PLANNER=(nav2_factory/send_goal.py "$GOAL_X" "$GOAL_Y" --timeout 420) ;;
  B) PLANNER=(nav_rl/hybrid_planner.py --model eval/results/train_hybrid_dynfix_1011.zip \
       --goal-world "$GOAL_X" "$GOAL_Y" --horizon "$HORIZON" \
       --scan-topic /scan_filtered --max-sim-seconds 90) ;;
  C) PLANNER=(nav_rl/e2e_planner.py --model eval/results/train_e2e_dyn_1011.zip \
       --goal-odom "$GOAL_X" "$GOAL_Y" --scan-topic /scan_filtered --max-sim-seconds 90) ;;
esac

# ---- attempt 循环（含 H2 监督器 + 录制）----
ATTEMPT=0; MAXA=3; NEWERR=0
while [ $ATTEMPT -lt $MAXA ]; do
  ATTEMPT=$((ATTEMPT+1))
  [ "$ATTEMPT" -gt 1 ] && start_nav_fresh
  ERR0=$(grep -c "Transform data too old" $T/nav.log 2>/dev/null); ERR0=${ERR0:-0}; ERR0=${ERR0//[^0-9]/}

  rm -f $DEMO_DIR/rec.done
  touch $DEMO_DIR/rec.on                      # 开录
  setsid nohup env ROS_DOMAIN_ID=$LANE python3 eval/isaac_policy_eval.py \
    --goal-world $GOAL_X $GOAL_Y --tag "$TAG" --goal-tol $TOL --max-sim-seconds 280 \
    > $T/eval_${TAG}.log 2>&1 &
  REC=$!
  sleep 3
  ROS_DOMAIN_ID=$LANE timeout 500 python3 "${PLANNER[@]}"
  PEXIT=$?
  sleep 2
  kill -INT $REC 2>/dev/null
  sleep 2
  rm -f $DEMO_DIR/rec.on                      # 关录，等相机把 gif/mp4 落盘
  for i in $(seq 1 40); do [ -f $DEMO_DIR/rec.done ] && break; sleep 2; done

  if [ "$PLAN" = "A" ] || [ "$PLAN" = "B" ]; then
    ERR1=$(grep -c "Transform data too old" $T/nav.log 2>/dev/null); ERR1=${ERR1:-0}; ERR1=${ERR1//[^0-9]/}
  else ERR0=0; ERR1=0; fi
  NEWERR=$((ERR1-ERR0))
  echo "[$TAG] attempt $ATTEMPT: exit=$PEXIT new_tf_errors=$NEWERR"
  [ "$NEWERR" -eq 0 ] && break
  echo "[$TAG] WEDGE -> restart nav and retry"
  rm -f $DEMO_DIR/${TAG}.gif $DEMO_DIR/${TAG}.mp4
done

# ---- 落盘 ----
mkdir -p eval/results/logs
if [ "$PLAN" = "A" ] || [ "$PLAN" = "B" ]; then
  cp $T/nav.log "eval/results/logs/nav_${TAG}.log" 2>/dev/null
  echo "lane=$LANE attempts_used=$ATTEMPT new_tf_errors=${NEWERR:-0}" >> "eval/results/logs/nav_${TAG}.log"
  [ "$MODE" = "dyn" ] && cp $T/nav.log "eval/results/logs/nav_${TAG}.log" 2>/dev/null
else
  echo "plan C is policy-only (no nav2 stack); no nav log by design (lane=$LANE mode=$MODE)" \
    > "eval/results/logs/nav_${TAG}.txt"
fi

# 成功轮才把录像收为交付名
ERR=$(python3 -c "import json;print(json.load(open('eval/results/isaac_${TAG}_summary.json'))['end_err_m'])" 2>/dev/null)
OK=0
[ -n "$ERR" ] && python3 -c "import sys; sys.exit(0 if float('$ERR') < $TOL else 1)" && OK=1
if [ "$OK" = "1" ]; then
  SUF="_static"; [ "$MODE" = "dyn" ] && SUF="_dyn"
  DEST_G="eval/results/demo_${PLAN}${SUF}.gif"; DEST_M="eval/results/demo_${PLAN}${SUF}.mp4"
  if [ ! -f "$DEST_G" ] && [ -f "$DEMO_DIR/${TAG}.gif" ]; then
    cp "$DEMO_DIR/${TAG}.gif" "$DEST_G"; cp "$DEMO_DIR/${TAG}.mp4" "$DEST_M"
    echo "[$TAG] => $(basename $DEST_G) (err=$ERR)"
  fi
else
  rm -f $DEMO_DIR/${TAG}.gif $DEMO_DIR/${TAG}.mp4
fi
grep -o '{.*}' $T/eval_${TAG}.log | tail -1
echo "=== [$TAG] $(date +%H:%M:%S) done (attempts=$ATTEMPT ok=$OK) ==="
