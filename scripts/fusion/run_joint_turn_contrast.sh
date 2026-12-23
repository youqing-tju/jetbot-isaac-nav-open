#!/usr/bin/env bash
set -euo pipefail

root=$(realpath "$1")
terminal=$(realpath "$2")
cache=$(realpath "$3")
runtime=${JETBOT_SIM_PYTHON:-/home/admin/isaacsim/python.sh}
start="$terminal/fit-radius29/update-1200.zip"
shared="$terminal/replay-inputs"
cd "$root/source-contrast"
export PYTHONPATH="$PWD" PYTHONUTF8=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
trap 'status=$?; printf "%s status=%s\n" "$(date -Is)" "$status" > "$root/contrast.exit"' EXIT

while [[ ! -s "$root/campaign.exit" ]]; do
    kill -0 "$(cat "$root/campaign.pid")" 2>/dev/null || exit 1
    sleep 5
done
grep -q ' status=0$' "$root/campaign.exit"
"$runtime" - "$root" <<'PY'
from collections import defaultdict
import json
from pathlib import Path
import sys
from office_nav.fusion.randomized_tasks import check_split_isolation, read_bank, write_bank

root = Path(sys.argv[1])
bank = read_bank(root / "banks/paired-train.json", expected_split="train")
arm = json.loads((root/"pair-replays/swap-side/result.json").read_text(encoding="utf-8"))
ids = set(arm["tasks"])
base_groups = {row["pair_id"] for row in bank["tasks"] if row["id"] in ids}
variants = defaultdict(list)
for row in bank["tasks"]:
    if row["pair_id"] in base_groups and row["variant"] == 0:
        variants[row["pair_id"]].append(row)
rows = []
for pair, (left, right) in sorted(variants.items()):
    assert (left["pass_side"], right["pass_side"]) == (1, -1)
    rows.extend((left, right, dict(left, id=pair + "-empty-0", family="route", obstacle=None,
                                   route_family=left["layout_id"] + "/route", pass_side=0,
                                   open_route_xy=left["reference_xy"])))
manifest = dict(bank, tasks=rows)
check_split_isolation(manifest, read_bank(root/"banks/paired-val.json", expected_split="validation"))
assert len(base_groups) == 36 and len(rows) == 108
write_bank(root / "banks/paired-contrast-train.json", manifest)
PY

echo "$(date -Is) start matched training views"
"$runtime" -u isaaclab_ext/paired_box_rollout.py --headless --enable_cameras --device cuda:0 --num-envs 54 \
    --observe-only --training-pairs --seed 6130 --model "$cache" --bank "$root/banks/paired-contrast-train.json" \
    --out "$root/matched-train" > "$root/matched-train.log" 2>&1
test -s "$root/matched-train/result.json"
echo "$(date -Is) done matched training views"
echo "$(date -Is) start contrast fit"
"$runtime" -u isaaclab_ext/fit_stop_imitation.py --parent "$cache" --initialize "$start" \
    --reference "$shared/stop-preservation" --recovery-reference "$shared/stall-wide" \
    --retention "$shared/retention" --extra-retention "$root/pair-replays/swap-side" --extra-retention-batch 96 \
    --anchor-to-initialization --anchor-base-only --retention-weight 16 --goal-relabel-weight 10 \
    --relabel-align-m .029 --minimum-turn .26 --learning-rate .00006 --seed 430 --threads 4 \
    --pair-contrast "$root/matched-train" --pair-contrast-weight 8 --updates 2400 --save-every 600 \
    --out "$root/fit-depth-contrast" > "$root/fit-depth-contrast.log" 2>&1
test -s "$root/fit-depth-contrast/result.json"
echo "$(date -Is) done contrast fit"

while [[ ! -s "$root/wall-capture.exit" ]]; do
    kill -0 "$(cat "$root/wall-capture.pid")" 2>/dev/null || break
    sleep 5
done

evaluate() {
    local suite=$1 goal=guided
    local base="$root/eval/fit-depth-contrast-2400"
    if [[ "$suite" == stop ]]; then goal=final; fi
    mkdir -p "$base"
    echo "$(date -Is) start contrast validation $suite"
    "$runtime" -u isaaclab_ext/train_randomized_fusion.py --headless --enable_cameras --depth-only --device cuda:0 \
        --model "$root/fit-depth-contrast/update-2400.zip" --bank "$root/banks/$suite-val.json" --split validation \
        --goal-mode "$goal" --num-envs 30 --out "$base/$suite" > "$base/$suite.log" 2>&1
    test -s "$base/$suite/result.json"
    echo "$(date -Is) done contrast validation $suite"
}

observe() {
    echo "$(date -Is) start contrast action probe"
    "$runtime" -u isaaclab_ext/paired_box_rollout.py --headless --enable_cameras --device cuda:0 --num-envs 36 \
        --observe-only --model "$start" --model "$root/fit-swap-side/update-2400.zip" \
        --model "$root/fit-depth-contrast/update-1200.zip" --model "$root/fit-depth-contrast/update-2400.zip" \
        --bank "$root/banks/paired-val.json" --out "$root/diagnostic-contrast/observations" \
        > "$root/diagnostic-contrast/observations.log" 2>&1
    test -s "$root/diagnostic-contrast/observations/result.json"
    echo "$(date -Is) done contrast action probe"
}

loop() {
    echo "$(date -Is) start contrast closed loop"
    "$runtime" -u isaaclab_ext/paired_box_rollout.py --headless --enable_cameras --device cuda:0 --num-envs 36 \
        --model "$root/fit-depth-contrast/update-2400.zip" --bank "$root/banks/paired-val.json" \
        --out "$root/diagnostic-contrast/closed-loop" > "$root/diagnostic-contrast/closed-loop.log" 2>&1
    test -s "$root/diagnostic-contrast/closed-loop/result.json"
    echo "$(date -Is) done contrast closed loop"
}

wait_pair() {
    local status=0
    wait "$1" || status=1
    wait "$2" || status=1
    return "$status"
}

mkdir -p "$root/diagnostic-contrast"
evaluate box & a=$!
sleep 6
observe & b=$!
wait_pair "$a" "$b"
evaluate stop & a=$!
sleep 6
evaluate wait & b=$!
wait_pair "$a" "$b"
python3 scripts/fusion/score_stop_imitation.py "$root" > "$root/validation-with-contrast.json"
loop
