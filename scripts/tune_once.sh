#!/usr/bin/env bash
# 吞吐调参单次实验: bash tune_once.sh <n_envs> [decimation] [--gpu-physics]
# 等到出现 3 条 fps 记录（最长 360 秒），取末条作为稳定吞吐，然后自动清理
N=$1
DECIM=${2:-3}
EXTRA=${3:-}
cd /home/admin/jetbot-isaac-nav
LOG=/tmp/tune_n${N}$( [ -n "$EXTRA" ] && echo _gpu || echo "" ).log

setsid nohup env PYTHONUNBUFFERED=1 /home/admin/isaacsim/python.sh rl/train.py \
  --algo ppo --scene room --timesteps 100000000 --n-envs "$N" --decimation "$DECIM" $EXTRA \
  > "$LOG" 2>&1 < /dev/null &

# 轮询：等第三条 fps（前两条含启动抖动）
for i in $(seq 1 360); do
  sleep 1
  CNT=$(grep -ac 'fps' "$LOG" 2>/dev/null)
  CNT=${CNT:-0}
  if [ "$CNT" -ge 3 ]; then
    sleep 5
    break
  fi
done

FPS=$(grep -a 'fps' "$LOG" | tail -1 | awk -F'|' '{print $3}' | tr -d ' ')
STEPS=$(grep -a 'total_timesteps' "$LOG" | tail -1 | awk -F'|' '{print $3}' | tr -d ' ')
pkill -9 -f 'rl/train\.py'
sleep 3
echo "RESULT n_envs=$N decimation=$DECIM extra=${EXTRA:-none} fps=${FPS:-NA} steps=${STEPS:-0} vram_peak_sample=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader)"
