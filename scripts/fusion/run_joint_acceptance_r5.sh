#!/usr/bin/env bash
set -euo pipefail

root=$(realpath "$1")
r1=$(realpath "$2")
r4=$(realpath "$3")
prior=$(realpath "$4")
parent=$5
runtime=${JETBOT_SIM_PYTHON:-/home/admin/isaacsim/python.sh}
cd "$root/source"
export PYTHONPATH="$PWD" PYTHONUTF8=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
status_file="$root/campaign.exit"
trap 'status=$?; printf "%s status=%s\n" "$(date -Is)" "$status" > "$status_file"' EXIT

printf '%s waiting for round 4 evaluation\n' "$(date -Is)"
while [[ ! -s "$r4/campaign.exit" ]]; do
    kill -0 "$(cat "$r4/campaign.pid")" 2>/dev/null || exit 1
    sleep 10
done
grep -q ' status=0$' "$r4/campaign.exit"
if [[ -s "$r4/skipped.txt" ]]; then
    cp "$r4/skipped.txt" "$root/skipped.txt"
    cat "$root/skipped.txt"
    exit 0
fi
mkdir -p "$root/banks" "$root/eval"
cp "$r4"/banks/{box,stop,wait}-val.json "$root/banks/"
python3 - "$r4" "$root" <<'PY'
import json
from pathlib import Path
import sys
r4, root = (Path(arg) for arg in sys.argv[1:])
scores = json.loads((r4 / 'validation-through-wait.json').read_text())
for label, s in scores.items():
    if s['stop']['passes'] and s['wait']['passes'] and not s['box']['collision'] and s['box']['safe_arrival_within_30cm'] >= 10:
        (root / 'skipped.txt').write_text(f'{label} reached all Lab development gates\n')
        break
selected = json.loads((r4 / 'selected-parent.json').read_text())
(root / 'selected-parent.json').write_text(json.dumps(selected, indent=2) + '\n')
(root / 'selected-parent.txt').write_text(f'{selected["checkpoint"]}\n{selected["reference_replay"]}\n')
PY
test ! -s "$root/skipped.txt" || { cat "$root/skipped.txt"; exit 0; }
mapfile -t selected < "$root/selected-parent.txt"
initial=${selected[0]}
reference=${selected[1]}
sha256sum "$parent" "$initial" "$reference/replay.npz" "$r4/correction/replay.npz" \
    "$r4/matched-train-routes.json" > "$root/inputs.sha256"
(cd "$root" && sha256sum banks/*.json > banks.sha256)

wait_pair() {
    local status=0
    wait "$1" || status=1
    wait "$2" || status=1
    return "$status"
}

fit_arm() {
    local width=$1
    "$runtime" -u isaaclab_ext/fit_stop_imitation.py --parent "$parent" --actor-width "$width" \
        --reference "$r1/stop-preservation" --retention "$prior/retention" --initialize "$initial" \
        --recovery-reference "$reference" --extra-retention "$r4/correction" \
        --extra-retention-tasks "$r4/matched-train-routes.json" --anchor-to-initialization --anchor-base-only \
        --extra-retention-batch 96 --retention-weight 12 --goal-relabel-weight 10 --minimum-turn .26 \
        --updates 4000 --save-every 2000 --learning-rate .00010 --seed 423 --threads 4 \
        --out "$root/fit-$width" > "$root/fit-$width.log" 2>&1
}
printf '%s compare 128 and 256 hidden units with matched training\n' "$(date -Is)"
fit_arm 128 & a=$!
fit_arm 256 & b=$!
wait_pair "$a" "$b"

evaluate() {
    local width=$1 suite=$2 goal=guided
    local label="$width-4000" checkpoint="$root/fit-$width/update-4000.zip"
    if [[ $suite == stop ]]; then goal=final; fi
    mkdir -p "$root/eval/$label"
    printf '%s start %s %s\n' "$(date -Is)" "$label" "$suite"
    "$runtime" -u isaaclab_ext/train_randomized_fusion.py --headless --enable_cameras --depth-only \
        --device cuda:0 --model "$checkpoint" --goal-mode "$goal" --bank "$root/banks/$suite-val.json" \
        --split validation --num-envs 30 --out "$root/eval/$label/$suite" > "$root/eval/$label/$suite.log" 2>&1
    test -s "$root/eval/$label/$suite/result.json"
    test ! -f "$root/eval/$label/$suite/error.txt"
    printf '%s done %s %s\n' "$(date -Is)" "$label" "$suite"
}
for suite in stop box wait; do
    evaluate 128 "$suite" & a=$!
    evaluate 256 "$suite" & b=$!
    wait_pair "$a" "$b"
    python3 scripts/fusion/score_stop_imitation.py "$root" > "$root/validation-through-$suite.json"
done
