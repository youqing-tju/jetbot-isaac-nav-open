#!/usr/bin/env bash
set -euo pipefail

root=$(realpath "$1")
r7=$(realpath "$2")
base=$(realpath "$3")
r1=$(realpath "$4")
r3=$(realpath "$5")
r4=$(realpath "$6")
parent=$(realpath "$7")
runtime=${JETBOT_SIM_PYTHON:-/home/admin/isaacsim/python.sh}
initial="$r7/depth-frozen/final.zip"
cd "$root/source"
export PYTHONPATH="$PWD" PYTHONUTF8=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
trap 'status=$?; printf "%s status=%s\n" "$(date -Is)" "$status" > "$root/campaign.exit"' EXIT

mkdir -p "$root/banks" "$root/eval" "$root/replay-inputs"
cp "$r7"/banks/{stop,box,wait}-val.json "$root/banks/"
(cd "$root" && sha256sum banks/*.json > banks.sha256)
cp -r "$r1/stop-preservation" "$base/retention" "$r3/stall-wide" "$r4/correction" "$root/replay-inputs/"
cp "$r4/matched-train-routes.json" "$root/replay-inputs/"
sha256sum "$parent" "$initial" "$root/replay-inputs"/*/replay.npz \
    "$root/replay-inputs/matched-train-routes.json" > "$root/inputs.sha256"

wait_pair() {
    local status=0
    wait "$1" || status=1
    wait "$2" || status=1
    return "$status"
}

fit() {
    local key=$1 radius=$2
    local replay="$root/replay-inputs"
    printf '%s fit %s\n' "$(date -Is)" "$key"
    "$runtime" -u isaaclab_ext/fit_stop_imitation.py --parent "$parent" --initialize "$initial" \
        --reference "$replay/stop-preservation" --recovery-reference "$replay/stall-wide" \
        --retention "$replay/retention" --extra-retention "$replay/correction" \
        --extra-retention-tasks "$replay/matched-train-routes.json" --extra-retention-batch 96 \
        --anchor-to-initialization --retention-weight 16 --goal-relabel-weight 10 --minimum-turn .26 \
        --relabel-align-m "$radius" --learning-rate .00006 --seed 429 --updates 2400 --save-every 1200 \
        --threads 4 --out "$root/fit-$key" > "$root/fit-$key.log" 2>&1
    test -s "$root/fit-$key/result.json"
    printf '%s fit finished %s\n' "$(date -Is)" "$key"
}

fit radius22 .022 & a=$!
fit radius29 .029 & b=$!
wait_pair "$a" "$b"

while [[ ! -s "$r7/campaign.exit" ]]; do
    kill -0 "$(cat "$r7/campaign.pid")" 2>/dev/null || exit 1
    sleep 6
done
grep -q ' status=0$' "$r7/campaign.exit"

evaluate() {
    local arm=$1 suite=$2 goal=guided
    local label="$arm-2400"
    if [[ $suite == stop ]]; then goal=final; fi
    mkdir -p "$root/eval/$label"
    printf '%s start %s %s\n' "$(date -Is)" "$label" "$suite"
    "$runtime" -u isaaclab_ext/train_randomized_fusion.py --headless --enable_cameras --depth-only --device cuda:0 \
        --model "$root/fit-$arm/update-2400.zip" --goal-mode "$goal" --bank "$root/banks/$suite-val.json" \
        --split validation --num-envs 30 --out "$root/eval/$label/$suite" > "$root/eval/$label/$suite.log" 2>&1
    test -s "$root/eval/$label/$suite/result.json"
    test ! -f "$root/eval/$label/$suite/error.txt"
    printf '%s done %s %s\n' "$(date -Is)" "$label" "$suite"
}

for suite in stop box wait; do
    evaluate radius22 "$suite" & a=$!
    evaluate radius29 "$suite" & b=$!
    wait_pair "$a" "$b"
    python3 scripts/fusion/score_stop_imitation.py "$root" > "$root/validation-through-$suite.json"
done
cp "$root/validation-through-wait.json" "$root/validation-summary.json"
