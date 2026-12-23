#!/usr/bin/env bash
set -euo pipefail

root=$(realpath "$1")
terminal=$(realpath "$2")
cache=$(realpath "$3")
per_layout=${4:-12}
seed=${5:-430}
runtime=${JETBOT_SIM_PYTHON:-/home/admin/isaacsim/python.sh}
start="$terminal/fit-radius29/update-1200.zip"
shared="$terminal/replay-inputs"
cd "$root/source"
export PYTHONPATH="$PWD" PYTHONUTF8=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
trap 'status=$?; printf "%s status=%s\n" "$(date -Is)" "$status" > "$root/campaign.exit"' EXIT

mkdir -p "$root/eval" "$root/diagnostic"
for part in 0 1; do
    grep -q ' status=0$' "$root/capture-$part.exit"
done
(cd "$root" && sha256sum banks/*.json > banks.sha256)
sha256sum "$cache" "$start" "$shared"/{stop-preservation,stall-wide,retention}/replay.npz > "$root/inputs.sha256"
"$runtime" scripts/fusion/prepare_box_pair_replay.py --capture "$root/capture-0" --capture "$root/capture-1" \
    --pairs-per-layout "$per_layout" --out "$root/pair-replays"

wait_pair() {
    local status=0
    wait "$1" || status=1
    wait "$2" || status=1
    return "$status"
}

fit() {
    local arm=$1
    printf '%s start fit %s\n' "$(date -Is)" "$arm"
    "$runtime" -u isaaclab_ext/fit_stop_imitation.py --parent "$cache" --initialize "$start" \
        --reference "$shared/stop-preservation" --recovery-reference "$shared/stall-wide" \
        --retention "$shared/retention" --extra-retention "$root/pair-replays/$arm" --extra-retention-batch 96 \
        --anchor-to-initialization --anchor-base-only --retention-weight 16 --goal-relabel-weight 10 \
        --relabel-align-m .029 --minimum-turn .26 --learning-rate .00006 --seed "$seed" \
        --updates 2400 --save-every 600 --threads 4 --out "$root/fit-$arm" > "$root/fit-$arm.log" 2>&1
    test -s "$root/fit-$arm/result.json"
    printf '%s done fit %s\n' "$(date -Is)" "$arm"
}

evaluate() {
    local arm=$1 step=$2 suite=$3 goal=guided base="$root/eval/fit-$1-$2"
    if [[ "$suite" == stop ]]; then goal=final; fi
    mkdir -p "$base"
    printf '%s start official %s %s %s\n' "$(date -Is)" "$arm" "$step" "$suite"
    "$runtime" -u isaaclab_ext/train_randomized_fusion.py --headless --enable_cameras --depth-only --device cuda:0 \
        --model "$root/fit-$arm/update-$step.zip" --bank "$root/banks/$suite-val.json" --split validation \
        --goal-mode "$goal" --num-envs 30 --out "$base/$suite" > "$base/$suite.log" 2>&1
    test -s "$base/$suite/result.json"
    test ! -f "$base/$suite/error.txt"
    printf '%s done official %s %s %s\n' "$(date -Is)" "$arm" "$step" "$suite"
}

paired_loop() {
    local name=$1 model=$2
    printf '%s start diagnostic %s\n' "$(date -Is)" "$name"
    "$runtime" -u isaaclab_ext/paired_box_rollout.py --headless --enable_cameras --device cuda:0 --num-envs 36 \
        --model "$model" --bank "$root/banks/paired-val.json" --out "$root/diagnostic/$name" \
        > "$root/diagnostic/$name.log" 2>&1
    test -s "$root/diagnostic/$name/result.json"
    printf '%s done diagnostic %s\n' "$(date -Is)" "$name"
}

paired_observe() {
    printf '%s start paired observation\n' "$(date -Is)"
    "$runtime" -u isaaclab_ext/paired_box_rollout.py --headless --enable_cameras --device cuda:0 --num-envs 36 \
        --model "$start" --model "$root/fit-same-side/update-1200.zip" --model "$root/fit-swap-side/update-1200.zip" \
        --model "$root/fit-same-side/update-2400.zip" --model "$root/fit-swap-side/update-2400.zip" \
        --bank "$root/banks/paired-val.json" --observe-only --out "$root/diagnostic/observations" \
        > "$root/diagnostic/observations.log" 2>&1
    test -s "$root/diagnostic/observations/result.json"
    printf '%s done paired observation\n' "$(date -Is)"
}

fit same-side & a=$!
fit swap-side & b=$!
wait_pair "$a" "$b"

for step in 1200 2400; do
    for suite in box stop wait; do
        evaluate same-side "$step" "$suite" & a=$!
        sleep 6
        evaluate swap-side "$step" "$suite" & b=$!
        wait_pair "$a" "$b"
        python3 scripts/fusion/score_stop_imitation.py "$root" > "$root/validation-through-$step-$suite.json"
    done
done
cp "$root/validation-through-2400-wait.json" "$root/validation-summary.json"

paired_observe & a=$!
sleep 6
paired_loop parent "$start" & b=$!
wait_pair "$a" "$b"
for step in 1200 2400; do
    paired_loop "same-side-$step" "$root/fit-same-side/update-$step.zip" & a=$!
    sleep 6
    paired_loop "swap-side-$step" "$root/fit-swap-side/update-$step.zip" & b=$!
    wait_pair "$a" "$b"
done
