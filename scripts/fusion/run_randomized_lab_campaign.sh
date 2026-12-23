#!/usr/bin/env bash
set -euo pipefail

repo=$(cd "$(dirname "$0")/../.." && pwd)
bank=$1
parent=$2
out=$3
num_envs=${4:-128}
steps=${5:-131072}
rollout=${6:-8192}
lab_python=${LAB_PYTHON:-/home/admin/isaacsim/python.sh}

mkdir -p "$out"
cd "$repo"
export PYTHONPATH="$repo" PYTHONUTF8=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

run_mode() {
    local name=$1 goal_mode=$2
    shift 2
    printf '%s %s started\n' "$(date -u +%FT%TZ)" "$name" | tee -a "$out/progress.log"
    "$lab_python" isaaclab_ext/train_randomized_fusion.py \
        --bank "$bank" --out "$out/$name" "$@" \
        --goal-mode "$goal_mode" --num-envs "$num_envs" --steps "$steps" --rollout-size "$rollout" \
        --headless --enable_cameras --device cuda:0 > "$out/$name.log" 2>&1
    if [[ ! -s "$out/$name/result.json" || ! -s "$out/$name/final.zip" ]]; then
        printf '%s %s incomplete\n' "$(date -u +%FT%TZ)" "$name" | tee -a "$out/progress.log"
        return 1
    fi
    printf '%s %s complete\n' "$(date -u +%FT%TZ)" "$name" | tee -a "$out/progress.log"
}

run_mode warm-guided guided --parent "$parent"
run_mode warm-final final --parent "$parent"
run_mode scratch-guided guided
