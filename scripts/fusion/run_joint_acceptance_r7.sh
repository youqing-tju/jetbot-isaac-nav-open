#!/usr/bin/env bash
set -euo pipefail

root=$(realpath "$1")
r6=$(realpath "$2")
runtime=${JETBOT_SIM_PYTHON:-/home/admin/isaacsim/python.sh}
cd "$root/source"
export PYTHONPATH="$PWD" PYTHONUTF8=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
trap 'status=$?; printf "%s status=%s\n" "$(date -Is)" "$status" > "$root/campaign.exit"' EXIT

initial="$r6/ppo-lr-1e-5/step-86016.zip"
sha256sum "$initial" "$r6/banks/ppo-train.json" > "$root/inputs.sha256"
mkdir -p "$root/banks" "$root/eval"
for suite in stop box wait; do
    if [[ -e "$root/banks/$suite-val.json" ]]; then
        cmp "$r6/banks/$suite-val.json" "$root/banks/$suite-val.json"
    else
        cp "$r6/banks/$suite-val.json" "$root/banks/"
    fi
done

"$runtime" -u - "$r6/banks/ppo-train.json" "$root/banks" <<'PY'
from collections import Counter
import json
import math
from pathlib import Path
import sys

from office_nav.fusion.randomized_tasks import FAMILIES, check_split_isolation, generate_bank, read_bank, write_bank
from office_nav.fusion.recovery_experiments import stationary_heading_bank

base = read_bank(sys.argv[1], expected_split="train")
banks = Path(sys.argv[2])
counts = {**dict.fromkeys(FAMILIES, 1), "stop": 72, "box": 144}
fresh = generate_bank("train", seed=2026120701, counts=counts)
stationary = stationary_heading_bank(fresh, seed=2026120702, per_layout=48)
new_boxes = [dict(task, id=task["id"].replace("train-box-", "train-r7-box-"))
             for task in fresh["tasks"] if task["family"] == "box"]
old_box_weight = sum(task["sample_weight"] for task in base["tasks"] if task["family"] == "box")
new_box_weight = sum(task["sample_weight"] for task in new_boxes)
new_boxes = [dict(task, sample_weight=task["sample_weight"] * old_box_weight / new_box_weight) for task in new_boxes]
targets = {"stationary_heading": .18, "near": .18, "stop": .06, "wait": .17, "box": .26, "other": .15}

def group(task):
    if task.get("recovery_band") == "stationary_heading":
        return "stationary_heading"
    if task.get("recovery_band"):
        return "near"
    if task.get("requires_clearance_window"):
        return "wait"
    return task["family"] if task["family"] in ("stop", "box") else "other"

rows = [*base["tasks"], *stationary["tasks"], *new_boxes]
totals = Counter()
for task in rows:
    totals[group(task)] += task["sample_weight"]
assert len({task["id"] for task in rows}) == len(rows)
assert set(totals) == set(targets)
tasks = [dict(task, sample_weight=task["sample_weight"] * targets[group(task)] / totals[group(task)]) for task in rows]
actual = {key: sum(task["sample_weight"] for task in tasks if group(task) == key) for key in targets}
assert all(math.isclose(value, actual[key]) for key, value in targets.items())
assert math.isclose(sum(task["sample_weight"] for task in tasks if task["id"].startswith("train-r7-box-")), .13)
bank = {**base, "tasks": tasks, "stage_weights": targets, "new_box_seed": fresh["seed"],
        "stationary_heading_seed": stationary["stationary_heading_seed"]}
for suite in ("stop", "box", "wait"):
    check_split_isolation(bank, read_bank(banks / f"{suite}-val.json", expected_split="validation"))
write_bank(banks / "ppo-train.json", bank)
print("Training cases", len(tasks), json.dumps(dict(Counter(map(group, tasks)))), "weights", json.dumps(actual), flush=True)
PY
(cd "$root" && sha256sum banks/*.json > banks.sha256)

wait_pair() {
    local status=0
    wait "$1" || status=1
    wait "$2" || status=1
    return "$status"
}

train() {
    local arm=$1 freeze=$2
    printf '%s start PPO %s\n' "$(date -Is)" "$arm"
    "$runtime" -u isaaclab_ext/train_randomized_fusion.py --headless --enable_cameras --depth-only --device cuda:0 \
        --bank "$root/banks/ppo-train.json" --goal-mode guided --parent "$initial" "$freeze" \
        --initial-action-std .012 --seed 7 --num-envs 64 --steps 172032 --rollout-size 10752 \
        --learning-rate .00001 --save-first-rollout --checkpoint-every 43008 \
        --out "$root/$arm" > "$root/$arm.log" 2>&1
    test -s "$root/$arm/result.json"
    test ! -f "$root/$arm/error.txt"
    printf '%s done PPO %s\n' "$(date -Is)" "$arm"
}

train depth-frozen --freeze-sensors & a=$!
sleep 12
train depth-trainable --freeze-lidar & b=$!
wait_pair "$a" "$b"

evaluate() {
    local arm=$1 steps=$2 suite=$3 goal=guided name=final.zip
    local label="$arm-$steps"
    if [[ $steps != 172032 ]]; then name="step-$steps.zip"; fi
    if [[ $suite == stop ]]; then goal=final; fi
    mkdir -p "$root/eval/$label"
    printf '%s start %s %s\n' "$(date -Is)" "$label" "$suite"
    "$runtime" -u isaaclab_ext/train_randomized_fusion.py --headless --enable_cameras --depth-only \
        --device cuda:0 --model "$root/$arm/$name" --goal-mode "$goal" --bank "$root/banks/$suite-val.json" \
        --split validation --num-envs 30 --out "$root/eval/$label/$suite" > "$root/eval/$label/$suite.log" 2>&1
    test -s "$root/eval/$label/$suite/result.json"
    test ! -f "$root/eval/$label/$suite/error.txt"
    printf '%s done %s %s\n' "$(date -Is)" "$label" "$suite"
}

for suite in stop box wait; do
    for steps in 86016 172032; do
        evaluate depth-frozen "$steps" "$suite" & a=$!
        evaluate depth-trainable "$steps" "$suite" & b=$!
        wait_pair "$a" "$b"
    done
    python3 scripts/fusion/score_stop_imitation.py "$root" > "$root/validation-through-$suite.json"
done
cp "$root/validation-through-wait.json" "$root/validation-summary.json"
