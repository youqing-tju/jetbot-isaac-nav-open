#!/usr/bin/env bash
set -euo pipefail

campaign=$(cd "$1" && pwd)
export PARENT_CHECKPOINT="$2"
seed="$3"
steps="$4"
export STOP_NUM_ENVS="$5"
runner="$campaign/source/scripts/fusion/run_recovery_case.sh"
cd "$campaign"
overall=0

case_run() {
    local name="$1"
    if bash "$runner" "$campaign" "$name" "$seed" "$steps"; then
        return 0
    fi
    printf '%s failed %s seed %s\n' "$(date -Is)" "$name" "$seed" >&2
    return 1
}

case_run stop-base & base=$!
sleep 15
case_run stop-speed & speed=$!
wait "$base" || overall=1
wait "$speed" || overall=1
case_run stop-strong || overall=1

lab_python=${LAB_PYTHON:-/home/admin/isaacsim/python.sh}
echo "$(date -Is) validating the frozen wait reference"
(
    cd "$campaign/source"
    export PYTHONPATH="$PWD" PYTHONUTF8=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
    "$lab_python" isaaclab_ext/train_randomized_fusion.py --bank "$campaign/banks/wait-val.json" \
        --split validation --seed 1 --num-envs 30 --model "$PARENT_CHECKPOINT" --goal-mode guided \
        --headless --enable_cameras --device cuda:0 --depth-only --out "$campaign/wait-reference-seed$seed"
) > "$campaign/wait-reference-seed$seed.log" 2>&1
if [[ ! -s "$campaign/wait-reference-seed$seed/result.json" || -f "$campaign/wait-reference-seed$seed/error.txt" ]]; then
    printf '%s seed=%s status=1 waiting-reference-failed\n' "$(date -Is)" "$seed" > "campaign-seed$seed.exit"
    exit 1
fi

# The 128-slot runs share the GPU only once the other process enters validation.
case_run wait-05-long & low=$!
while kill -0 "$low" 2>/dev/null && [ ! -f "runs/wait-05-long-seed$seed/validation.log" ]; do
    sleep 3
done
case_run wait-25-long & high=$!
wait "$low" || overall=1
wait "$high" || overall=1
case_run wait-25-short || overall=1

if python3 "$campaign/source/scripts/fusion/summarize_recovery_campaign.py" "$campaign" > "campaign-seed$seed-summary.json.part"; then
    mv "campaign-seed$seed-summary.json.part" "campaign-seed$seed-summary.json"
else
    overall=1
fi
printf '%s seed=%s status=%s\n' "$(date -Is)" "$seed" "$overall" > "campaign-seed$seed.exit"
exit "$overall"
