#!/usr/bin/env bash
set -euo pipefail

repo=$(cd "$(dirname "$0")/../.." && pwd)
campaign=$(cd "$1" && pwd)
name=$2
seed=$3
steps=$4
prefix=${5:-}
stop_slots=${STOP_NUM_ENVS:-96}
lab_python=${LAB_PYTHON:-/home/admin/isaacsim/python.sh}
parent=${PARENT_CHECKPOINT:?Set the immutable warm-start checkpoint}
test -s "$parent"

training_flags=()
if [[ "${RECOVERY_SAVE_FIRST_ROLLOUT:-0}" == 1 ]]; then
    training_flags+=(--save-first-rollout)
fi
case "$name" in
    stop-base)     bank=stop-train; validation=stop-val; slots=$stop_slots; terminal=0.; mode=final ;;
    stop-speed)    bank=stop-train; validation=stop-val; slots=$stop_slots; terminal=.20; mode=final ;;
    stop-strong)   bank=stop-train; validation=stop-val; slots=$stop_slots; terminal=.60; mode=final ;;
    stop-continuous)
        bank=stop-train; validation=stop-val; slots=$stop_slots; terminal=0.; mode=final
        training_flags+=(--continuous-final-bearing) ;;
    wait-05-long)  bank=wait-05; validation=wait-val; slots=128; terminal=0.; mode=guided ;;
    wait-25-long)  bank=wait-25; validation=wait-val; slots=128; terminal=0.; mode=guided ;;
    wait-25-short) bank=wait-25; validation=wait-val; slots=384; terminal=0.; mode=guided ;;
    *) printf 'Unknown recovery experiment %s\n' "$name" >&2; exit 2 ;;
esac
if [[ ! "$prefix" =~ ^[a-zA-Z0-9_-]*$ || ! "$seed" =~ ^[0-9]+$ || ! "$steps" =~ ^[0-9]+$ ]]; then
    printf 'Invalid label, seed or step count\n' >&2
    exit 2
fi

job="$campaign/runs/$prefix$name-seed$seed"
mkdir -p "$campaign/runs"
mkdir "$job"
cd "$repo"
export PYTHONPATH="$repo" PYTHONUTF8=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
flags=(--headless --enable_cameras --device cuda:0 --depth-only --goal-mode "$mode")
printf '%s %s %s %s %s %s\n' "$name" "$seed" "$steps" "$slots" "$terminal" "$mode" > "$job/config.tsv"
printf '%s training begins %s\n' "$(date -Is)" "$job"
"$lab_python" isaaclab_ext/train_randomized_fusion.py --bank "$campaign/banks/$bank.json" \
    --parent "$parent" --seed "$seed" --steps "$steps" --num-envs "$slots" --rollout-size 10752 \
    --learning-rate 0.0003 --terminal-speed-weight "$terminal" --checkpoint-every 129024 \
    --out "$job/train" "${flags[@]}" "${training_flags[@]}" > "$job/train.log" 2>&1
if [[ ! -s "$job/train/result.json" || ! -s "$job/train/final.zip" || -f "$job/train/error.txt" ]]; then
    printf 'Training artifacts missing or failed for %s\n' "$job" >&2
    exit 1
fi
python3 -m zipfile -t "$job/train/final.zip" > "$job/checkpoint-integrity.log"
printf '%s training complete %s\n' "$(date -Is)" "$job"

"$lab_python" isaaclab_ext/train_randomized_fusion.py --bank "$campaign/banks/$validation.json" \
    --split validation --seed 1 --num-envs 30 --model "$job/train/final.zip" \
    --out "$job/validation" "${flags[@]}" > "$job/validation.log" 2>&1
if [[ ! -s "$job/validation/result.json" || -f "$job/validation/error.txt" ]]; then
    printf 'Validation artifacts missing or failed for %s\n' "$job" >&2
    exit 1
fi
printf '%s\n' "$(date -Is)" > "$job/done"
printf '%s validation complete %s\n' "$(date -Is)" "$job"
