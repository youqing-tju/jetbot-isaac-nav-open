#!/usr/bin/env bash
set -euo pipefail

repo=$(cd "$(dirname "$0")/../.." && pwd)
bank=$1
out=$2
shift 2
lab_python=${LAB_PYTHON:-/home/admin/isaacsim/python.sh}

mkdir -p "$out"
cd "$repo"
export PYTHONPATH="$repo" PYTHONUTF8=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

for slots in "$@"; do
    name="slots-$slots"
    rollout=$((10752 / slots * slots))
    printf '%s %s benchmark started\n' "$(date -u +%FT%TZ)" "$name" | tee -a "$out/progress.log"
    nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits \
        --loop-ms=500 > "$out/$name.gpu.csv" &
    sampler=$!
    status=0
    timeout 240 "$lab_python" isaaclab_ext/train_randomized_fusion.py \
        --bank "$bank" --out "$out/$name" --goal-mode guided --num-envs "$slots" \
        --steps "$((2 * rollout))" --rollout-size "$rollout" \
        --headless --enable_cameras --device cuda:0 --depth-only > "$out/$name.log" 2>&1 || status=$?
    kill "$sampler" 2>/dev/null || true
    wait "$sampler" 2>/dev/null || true
    if [[ "$status" -eq 0 && -s "$out/$name/result.json" && -s "$out/$name/final.zip" ]]; then
        printf '%s %s benchmark complete\n' "$(date -u +%FT%TZ)" "$name" | tee -a "$out/progress.log"
    else
        printf '%s %s benchmark incomplete (%s)\n' "$(date -u +%FT%TZ)" "$name" "$status" | tee -a "$out/progress.log"
    fi
done
