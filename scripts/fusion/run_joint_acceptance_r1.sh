#!/usr/bin/env bash
set -euo pipefail

root=$(realpath "$1")
prior=$(realpath "$2")
parent=$3
runtime=${JETBOT_SIM_PYTHON:-/home/admin/isaacsim/python.sh}
teacher="$prior/replay-3.5/update-7500.zip"
student="$prior/recover-12/update-6000.zip"
cd "$root/source"
export PYTHONPATH="$PWD" PYTHONUTF8=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
status_file="$root/campaign.exit"
trap 'status=$?; printf "%s status=%s\n" "$(date -Is)" "$status" > "$status_file"' EXIT

mkdir -p "$root/banks" "$root/eval"
cp "$prior"/banks/{box,stop,wait}-val.json "$prior"/banks/{box,stop}-train.json "$root/banks/"
sha256sum "$parent" "$teacher" "$student" > "$root/inputs.sha256"
(cd "$root" && sha256sum banks/*.json > banks.sha256)
printf '%s start low-box capture\n' "$(date -Is)"

capture_box() {
    local label=$1
    shift
    "$runtime" -u isaaclab_ext/collect_stop_imitation.py --headless --enable_cameras --device cuda:0 \
        --num-envs 48 --kind retention --require-safe-arrival --bank "$root/banks/box-train.json" \
        --parent "$parent" --retention-policy "$teacher" --stride 5 --max-ticks 720 --per-group 32 \
        --seed 414 --out "$root/$label" "$@" > "$root/$label.log" 2>&1
}

wait_pair() {
    local status=0
    wait "$1" || status=1
    wait "$2" || status=1
    return "$status"
}

capture_box teacher & control_pid=$!
capture_box correction --roll-in "$student" & correction_pid=$!
printf '%s %s\n' "$control_pid" "$correction_pid" > "$root/box-capture.pids"
wait_pair "$control_pid" "$correction_pid"

printf '%s match eligible route IDs\n' "$(date -Is)"
python3 - "$root" <<'PY'
import json
from pathlib import Path
import sys

root = Path(sys.argv[1])
reports = [json.loads((root / name / 'result.json').read_text()) for name in ('teacher', 'correction')]
selection = [{e['task_id'] for e in r['episodes'] if e['retained_samples'] > 0} for r in reports]
common = sorted(selection[0] & selection[1])
print('usable', [len(ids) for ids in selection], 'matched', len(common), flush=True)
if not common:
    raise SystemExit('No matched safe rollouts from the two collectors')
(root / 'matched-train-routes.json').write_text(json.dumps(common, indent=2) + '\n')
PY

printf '%s start stop preservation capture\n' "$(date -Is)"
"$runtime" -u isaaclab_ext/collect_stop_imitation.py --headless --enable_cameras --device cuda:0 \
    --num-envs 64 --kind reference --reference-policy "$student" --bank "$root/banks/stop-train.json" \
    --parent "$parent" --stride 1 --max-ticks 160 --seed 414 --out "$root/stop-preservation" \
    > "$root/stop-preservation.log" 2>&1

fit_arm() {
    local label=$1
    "$runtime" -u isaaclab_ext/fit_stop_imitation.py --parent "$parent" \
        --reference "$prior/reference" --retention "$prior/retention" \
        --initialize "$student" --recovery-reference "$root/stop-preservation" \
        --extra-retention "$root/$label" --extra-retention-tasks "$root/matched-train-routes.json" \
        --extra-retention-batch 96 --retention-weight 12 --goal-relabel-weight 10 --minimum-turn .26 \
        --updates 5000 --save-every 2500 --learning-rate .00015 --seed 415 --threads 4 \
        --out "$root/fit-$label" > "$root/fit-$label.log" 2>&1
}

printf '%s start paired actor fitting\n' "$(date -Is)"
fit_arm teacher & control_pid=$!
fit_arm correction & correction_pid=$!
wait_pair "$control_pid" "$correction_pid"

evaluate() {
    local arm=$1 updates=$2 suite=$3 goal=guided
    local label="$arm-$updates" checkpoint="$root/fit-$arm/update-$updates.zip"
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
    for updates in 2500 5000; do
        evaluate teacher "$updates" "$suite" & control_pid=$!
        evaluate correction "$updates" "$suite" & correction_pid=$!
        wait_pair "$control_pid" "$correction_pid"
    done
    python3 scripts/fusion/score_stop_imitation.py "$root" > "$root/validation-through-$suite.json"
done
