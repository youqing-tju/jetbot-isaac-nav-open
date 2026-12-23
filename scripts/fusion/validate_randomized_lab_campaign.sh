#!/usr/bin/env bash
set -euo pipefail

repo=$(cd "$(dirname "$0")/../.." && pwd)
bank=$1
campaign=$2
out=$3
lab_python=${LAB_PYTHON:-/home/admin/isaacsim/python.sh}
slots=${4:-72}

mkdir -p "$out"
cd "$repo"
export PYTHONPATH="$repo" PYTHONUTF8=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

for name in warm-guided warm-final scratch-guided; do
    test -s "$campaign/$name/final.zip" && test -s "$campaign/$name/result.json" || {
        printf 'Unfinished training result for %s\n' "$name" >&2
        exit 1
    }
    goal_mode=${name#*-}
    printf '%s %s validation started\n' "$(date -u +%FT%TZ)" "$name" | tee -a "$out/progress.log"
    "$lab_python" isaaclab_ext/train_randomized_fusion.py \
        --bank "$bank" --model "$campaign/$name/final.zip" --split validation \
        --goal-mode "$goal_mode" --num-envs "$slots" --out "$out/$name" \
        --headless --enable_cameras --device cuda:0 > "$out/$name.log" 2>&1
    test -s "$out/$name/result.json"
    printf '%s %s validation complete\n' "$(date -u +%FT%TZ)" "$name" | tee -a "$out/progress.log"
done
