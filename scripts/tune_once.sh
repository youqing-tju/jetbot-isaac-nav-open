#!/usr/bin/env bash
# Single throughput tuning run: bash tune_once.sh <n_envs> [decimation] [--gpu-physics]
# Wait for three FPS records (up to 360 seconds), take last as steady throughput, then clean up.
N=$1
DECIM=${2:-3}
EXTRA=${3:-}
cd /home/admin/jetbot-isaac-nav
LOG=/tmp/tune_n${N}$( [ -n "$EXTRA" ] && echo _gpu || echo "" ).log

setsid nohup env PYTHONUNBUFFERED=1 /home/admin/isaacsim/python.sh rl/train.py \
  --algo ppo --scene room --timesteps 100000000 --n-envs "$N" --decimation "$DECIM" $EXTRA \
  > "$LOG" 2>&1 < /dev/null &

# Poll for third FPS record (first two include startup jitter).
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
