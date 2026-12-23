#!/usr/bin/env bash
set -euo pipefail

root=$(realpath "$1")
prior=$(realpath "$2")
parent=$(realpath "$3")
runtime=${JETBOT_SIM_PYTHON:-/home/admin/isaacsim/python.sh}
cd "$root/source"
export PYTHONPATH="$PWD" PYTHONUTF8=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
trap 'status=$?; printf "%s status=%s\n" "$(date -Is)" "$status" > "$root/campaign.exit"' EXIT

mkdir -p "$root/banks" "$root/eval"
cp "$prior"/banks/{ppo-train,stop-val,box-val,wait-val}.json "$root/banks/"
(cd "$root" && sha256sum banks/*.json > banks.sha256)
sha256sum "$parent" > "$root/inputs.sha256"

wait_pair() {
    local status=0
    wait "$1" || status=1
    wait "$2" || status=1
    return "$status"
}

train() {
    local arm=$1 smoothness=$2 risk=$3
    printf '%s start %s\n' "$(date -Is)" "$arm"
    "$runtime" -u isaaclab_ext/train_randomized_fusion.py --headless --enable_cameras --depth-only --device cuda:0 \
        --bank "$root/banks/ppo-train.json" --goal-mode guided --parent "$parent" --freeze-sensors \
        --smoothness-weight "$smoothness" --box-risk-weight "$risk" --box-risk-range-m .65 \
        --initial-action-std .012 --seed 8 --num-envs 64 --steps 86016 --rollout-size 10752 \
        --learning-rate .00001 --save-first-rollout --checkpoint-every 43008 \
        --out "$root/$arm" > "$root/$arm.log" 2>&1
    test -s "$root/$arm/result.json"
    test ! -f "$root/$arm/error.txt"
    printf '%s done %s\n' "$(date -Is)" "$arm"
}

evaluate() {
    local arm=$1 steps=$2 suite=$3 goal=guided file=final.zip
    local label="$arm-$steps" directory="$root/eval/$arm-$steps"
    if [[ $steps != 86016 ]]; then file="step-$steps.zip"; fi
    if [[ $suite == stop ]]; then goal=final; fi
    mkdir -p "$directory"
    printf '%s start %s %s\n' "$(date -Is)" "$label" "$suite"
    "$runtime" -u isaaclab_ext/train_randomized_fusion.py --headless --enable_cameras --depth-only --device cuda:0 \
        --model "$root/$arm/$file" --goal-mode "$goal" --bank "$root/banks/$suite-val.json" \
        --split validation --num-envs 30 --out "$directory/$suite" > "$directory/$suite.log" 2>&1
    test -s "$directory/$suite/result.json"
    test ! -f "$directory/$suite/error.txt"
    printf '%s done %s %s\n' "$(date -Is)" "$label" "$suite"
}

train reward-control .05 0 & a=$!
sleep 12
train reward-no-smoothness 0 0 & b=$!
wait_pair "$a" "$b"

train reward-box-approach .05 .35 & third=$!
for steps in 43008 86016; do
    for arm in reward-control reward-no-smoothness; do
        evaluate "$arm" "$steps" stop
    done
done
wait "$third"
evaluate reward-box-approach 43008 stop & a=$!
evaluate reward-box-approach 86016 stop & b=$!
wait_pair "$a" "$b"
python3 scripts/fusion/score_stop_imitation.py "$root" > "$root/validation-through-stop.json"

for suite in box wait; do
    for steps in 43008 86016; do
        evaluate reward-control "$steps" "$suite" & a=$!
        evaluate reward-no-smoothness "$steps" "$suite" & b=$!
        wait_pair "$a" "$b"
    done
    evaluate reward-box-approach 43008 "$suite" & a=$!
    evaluate reward-box-approach 86016 "$suite" & b=$!
    wait_pair "$a" "$b"
    python3 scripts/fusion/score_stop_imitation.py "$root" > "$root/validation-through-$suite.json"
done
cp "$root/validation-through-wait.json" "$root/validation-summary.json"
