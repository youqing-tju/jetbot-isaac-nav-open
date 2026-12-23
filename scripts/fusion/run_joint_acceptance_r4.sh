#!/usr/bin/env bash
set -euo pipefail

root=$(realpath "$1")
r1=$(realpath "$2")
r2=$(realpath "$3")
r3=$(realpath "$4")
prior=$(realpath "$5")
parent=$6
runtime=${JETBOT_SIM_PYTHON:-/home/admin/isaacsim/python.sh}
cd "$root/source"
export PYTHONPATH="$PWD" PYTHONUTF8=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
status_file="$root/campaign.exit"
trap 'status=$?; printf "%s status=%s\n" "$(date -Is)" "$status" > "$status_file"' EXIT

printf '%s waiting for round 3 evaluation\n' "$(date -Is)"
while [[ ! -s "$r3/campaign.exit" ]]; do
    kill -0 "$(cat "$r3/campaign.pid")" 2>/dev/null || exit 1
    sleep 10
done
grep -q ' status=0$' "$r3/campaign.exit"
mkdir -p "$root/banks" "$root/eval"
cp "$r2"/banks/{box,stop,wait}-val.json "$r2/banks/box-train.json" "$root/banks/"
python3 - "$r1" "$r2" "$r3" "$root" <<'PY'
import json
from pathlib import Path
import sys
*runs, root = [Path(arg) for arg in sys.argv[1:]]
candidates = [(run, label, suites) for run in runs
              for label, suites in json.loads((run / 'validation-through-wait.json').read_text()).items()]
def rank(item):
    suites = item[2]
    return (suites['wait']['passes'], -suites['box']['collision'],
            suites['box']['safe_arrival_within_30cm'], suites['stop']['success'])
run, label, suites = max(candidates, key=rank)
arm, updates = label.rsplit('-', 1)
initial = run / f'fit-{arm}' / f'update-{updates}.zip'
refs = [runs[-1] / f'stall-{arm}' for arm in ('narrow', 'wide')]
reference = max(refs, key=lambda folder: json.loads((folder / 'result.json').read_text())['demonstrated_cases'])
(root / 'selected-parent.json').write_text(json.dumps({'label': label, 'scores': suites,
    'checkpoint': str(initial), 'reference_replay': str(reference)}, indent=2) + '\n')
(root / 'selected-parent.txt').write_text(f'{initial}\n{reference}\n')
for _, label, s in candidates:
    if s['stop']['passes'] and s['wait']['passes'] and not s['box']['collision'] and s['box']['safe_arrival_within_30cm'] >= 10:
        (root / 'skipped.txt').write_text(f'{label} reached all Lab development gates\n')
        break
PY
test ! -s "$root/skipped.txt" || { cat "$root/skipped.txt"; exit 0; }
mapfile -t selected < "$root/selected-parent.txt"
initial=${selected[0]}
reference=${selected[1]}
sha256sum "$parent" "$initial" > "$root/inputs.sha256"
(cd "$root" && sha256sum banks/*.json > banks.sha256)

wait_pair() {
    local status=0
    wait "$1" || status=1
    wait "$2" || status=1
    return "$status"
}
capture() {
    local label=$1
    shift
    "$runtime" -u isaaclab_ext/collect_stop_imitation.py --headless --enable_cameras --device cuda:0 \
        --num-envs 48 --kind retention --require-safe-arrival --box-path-reference --box-focus-m .85 \
        --bank "$root/banks/box-train.json" --parent "$parent" --stride 2 --max-ticks 720 --per-group 22 \
        --seed 416 --out "$root/$label" "$@" > "$root/$label.log" 2>&1
}
printf '%s capture matched near-box corrective states\n' "$(date -Is)"
capture teacher & a=$!
capture correction --roll-in "$initial" --box-roll-in & b=$!
wait_pair "$a" "$b"
python3 - "$root" <<'PY'
import json
from pathlib import Path
import sys
root = Path(sys.argv[1])
reports = [json.loads((root / arm / 'result.json').read_text()) for arm in ('teacher', 'correction')]
good = [{e['task_id'] for e in report['episodes'] if e['retained_samples']} for report in reports]
matched = sorted(good[0] & good[1])
print('retained by arm', [len(ids) for ids in good], 'matched', len(matched), flush=True)
if not matched:
    raise SystemExit('No matched safe evaluation paths for training')
(root / 'matched-train-routes.json').write_text(json.dumps(matched, indent=2) + '\n')
PY

fit_arm() {
    local label=$1
    "$runtime" -u isaaclab_ext/fit_stop_imitation.py --parent "$parent" \
        --reference "$r1/stop-preservation" --retention "$prior/retention" --initialize "$initial" \
        --recovery-reference "$reference" --extra-retention "$root/$label" \
        --extra-retention-tasks "$root/matched-train-routes.json" --anchor-to-initialization --anchor-base-only \
        --extra-retention-batch 96 --retention-weight 12 --goal-relabel-weight 10 --minimum-turn .26 \
        --updates 4000 --save-every 2000 --learning-rate .00010 --seed 423 --threads 4 \
        --out "$root/fit-$label" > "$root/fit-$label.log" 2>&1
}
printf '%s start matched fits\n' "$(date -Is)"
fit_arm teacher & a=$!
fit_arm correction & b=$!
wait_pair "$a" "$b"

evaluate() {
    local arm=$1 suite=$2 goal=guided
    local label="$arm-4000" checkpoint="$root/fit-$arm/update-4000.zip"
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
    evaluate teacher "$suite" & a=$!
    evaluate correction "$suite" & b=$!
    wait_pair "$a" "$b"
    python3 scripts/fusion/score_stop_imitation.py "$root" > "$root/validation-through-$suite.json"
done
