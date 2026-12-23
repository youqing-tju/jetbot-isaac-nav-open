#!/usr/bin/env bash
set -euo pipefail

root=$(realpath "$1")
r1=$(realpath "$2")
r2=$(realpath "$3")
prior=$(realpath "$4")
parent=$5
runtime=${JETBOT_SIM_PYTHON:-/home/admin/isaacsim/python.sh}
cd "$root/source"
export PYTHONPATH="$PWD" PYTHONUTF8=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
status_file="$root/campaign.exit"
trap 'status=$?; printf "%s status=%s\n" "$(date -Is)" "$status" > "$status_file"' EXIT

printf '%s waiting for round 2 evaluation\n' "$(date -Is)"
while [[ ! -s "$r2/campaign.exit" ]]; do
    kill -0 "$(cat "$r2/campaign.pid")" 2>/dev/null || exit 1
    sleep 10
done
grep -q ' status=0$' "$r2/campaign.exit"
mkdir -p "$root/banks" "$root/eval"
cp "$r2"/banks/{box,stop,wait}-val.json "$r2/banks/stop-r2-train.json" "$root/banks/"
python3 - "$r1" "$r2" "$root" <<'PY'
import json
from pathlib import Path
import sys
r1, r2, root = (Path(arg) for arg in sys.argv[1:])
candidates = [(run, label, suites) for run in (r1, r2)
              for label, suites in json.loads((run / 'validation-through-wait.json').read_text()).items()]
run, label, suites = max(candidates, key=lambda item: (item[2]['wait']['passes'], -item[2]['box']['collision'],
                          item[2]['box']['safe_arrival_within_30cm'], item[2]['stop']['success']))
arm, updates = label.rsplit('-', 1)
path = run / f'fit-{arm}' / f'update-{updates}.zip'
capture_student = json.loads((r2 / 'selected-parent.json').read_text())['checkpoint']
(root / 'selected-parent.json').write_text(json.dumps({'label': label, 'scores': suites,
    'checkpoint': str(path), 'capture_student': capture_student}, indent=2) + '\n')
(root / 'selected-parent.txt').write_text(f'{path}\n{capture_student}\n')
print('round 3 initialization', label, flush=True)
PY
mapfile -t selected < "$root/selected-parent.txt"
initial=${selected[0]}
capture_student=${selected[1]}
sha256sum "$parent" "$initial" "$capture_student" > "$root/inputs.sha256"
(cd "$root" && sha256sum banks/*.json > banks.sha256)

wait_pair() {
    local status=0
    wait "$1" || status=1
    wait "$2" || status=1
    return "$status"
}
capture() {
    local label=$1 radius=$2
    "$runtime" -u isaaclab_ext/collect_stop_imitation.py --headless --enable_cameras --device cuda:0 \
        --num-envs 48 --kind reference --bank "$root/banks/stop-r2-train.json" --parent "$parent" \
        --roll-in "$capture_student" --roll-in-to-stall --minimum-turn .26 --reference-align-m "$radius" \
        --stride 1 --max-ticks 160 --seed 417 --out "$root/stall-$label" > "$root/stall-$label.log" 2>&1
}
printf '%s compare analytical alignment radii on identical train tasks\n' "$(date -Is)"
capture narrow .022 & a=$!
capture wide .029 & b=$!
wait_pair "$a" "$b"

fit_arm() {
    local label=$1
    "$runtime" -u isaaclab_ext/fit_stop_imitation.py --parent "$parent" \
        --reference "$r1/stop-preservation" --retention "$prior/retention" --initialize "$initial" \
        --recovery-reference "$root/stall-$label" --extra-retention "$r1/teacher" \
        --extra-retention-tasks "$r1/matched-train-routes.json" \
        --extra-retention-batch 96 --retention-weight 12 --goal-relabel-weight 10 --minimum-turn .26 \
        --updates 3000 --save-every 1500 --learning-rate .00008 --seed 421 --threads 4 \
        --out "$root/fit-$label" > "$root/fit-$label.log" 2>&1
}
printf '%s start matching fits with radii as sole capture change\n' "$(date -Is)"
fit_arm narrow & a=$!
fit_arm wide & b=$!
wait_pair "$a" "$b"

evaluate() {
    local arm=$1 suite=$2 goal=guided
    local label="$arm-3000" checkpoint="$root/fit-$arm/update-3000.zip"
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
    evaluate narrow "$suite" & a=$!
    evaluate wide "$suite" & b=$!
    wait_pair "$a" "$b"
    python3 scripts/fusion/score_stop_imitation.py "$root" > "$root/validation-through-$suite.json"
done
