#!/usr/bin/env bash
# Re-run the original stop reward with each of the two final-goal encodings.
set -euo pipefail

campaign=$(cd "$1" && pwd)
export PARENT_CHECKPOINT="$2"
export STOP_NUM_ENVS=64 RECOVERY_SAVE_FIRST_ROLLOUT=1
seed=3
steps=258048
runner="$campaign/source/scripts/fusion/run_recovery_case.sh"
cd "$campaign"
test -s "$PARENT_CHECKPOINT"
test -f "$runner"

bash "$runner" "$campaign" stop-base "$seed" "$steps" & base=$!
sleep 15
bash "$runner" "$campaign" stop-continuous "$seed" "$steps" & continuous=$!

while kill -0 "$base" 2>/dev/null || kill -0 "$continuous" 2>/dev/null; do
    nvidia-smi --query-gpu=memory.used,memory.free,utilization.gpu --format=csv,noheader,nounits \
        | awk -v time="$(date -Is)" '{print time "," $0}' >> stop-bearing-seed3-gpu.csv || true
    sleep 5
done

status=0
wait "$base" || status=1
wait "$continuous" || status=1
if (( status == 0 )); then
    if python3 "$campaign/source/scripts/fusion/summarize_recovery_campaign.py" "$campaign" > stop-bearing-seed3-summary.json.part; then
        mv stop-bearing-seed3-summary.json.part stop-bearing-seed3-summary.json
    else
        status=1
    fi
fi
printf '%s seed=%s status=%s\n' "$(date -Is)" "$seed" "$status" > stop-bearing-seed3.exit
exit "$status"
