#!/usr/bin/env bash
set -euo pipefail

root=$(realpath "$1")
prior=$(realpath "$2")
shift 2
runs=("$@")
r5=${runs[4]}
runtime=${JETBOT_SIM_PYTHON:-/home/admin/isaacsim/python.sh}
cd "$root/source"
export PYTHONPATH="$PWD" PYTHONUTF8=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
status_file="$root/campaign.exit"
trap 'status=$?; printf "%s status=%s\n" "$(date -Is)" "$status" > "$status_file"' EXIT

printf '%s waiting for actor-capacity evaluation\n' "$(date -Is)"
while [[ ! -s "$r5/campaign.exit" ]]; do
    kill -0 "$(cat "$r5/campaign.pid")" 2>/dev/null || exit 1
    sleep 10
done
grep -q ' status=0$' "$r5/campaign.exit"
if [[ -s "$r5/skipped.txt" ]]; then
    cp "$r5/skipped.txt" "$root/skipped.txt"
    cat "$root/skipped.txt"
    exit 0
fi
mkdir -p "$root/banks" "$root/eval"
cp "$r5"/banks/{box,stop,wait}-val.json "$root/banks/"
python3 - "$root" "${runs[@]}" <<'PY'
import json
from pathlib import Path
import sys
root, *runs = [Path(a) for a in sys.argv[1:]]
candidates = [(run, label, s) for run in runs for label, s in
              json.loads((run / 'validation-through-wait.json').read_text()).items()]
for _, label, s in candidates:
    if s['stop']['passes'] and s['wait']['passes'] and not s['box']['collision'] and s['box']['safe_arrival_within_30cm'] >= 10:
        (root / 'skipped.txt').write_text(f'{label} reached all Lab development gates\n')
        break
chosen = [item for item in candidates if not item[1].startswith('256-') and item[2]['wait']['passes']]
if not chosen:
    raise SystemExit('No compatible joint-training initialization')
run, label, s = max(chosen, key=lambda item: (-item[2]['box']['collision'], item[2]['box']['safe_arrival_within_30cm'],
                                           item[2]['stop']['success']))
arm, time = label.rsplit('-', 1)
path = run / f'fit-{arm}' / f'update-{time}.zip'
(root / 'selected-parent.json').write_text(json.dumps({'label': label, 'scores': s, 'checkpoint': str(path)}, indent=2) + '\n')
(root / 'selected-parent.txt').write_text(str(path) + '\n')
PY
test ! -s "$root/skipped.txt" || { cat "$root/skipped.txt"; exit 0; }
initial=$(cat "$root/selected-parent.txt")
sha256sum "$initial" > "$root/inputs.sha256"

"$runtime" -u - "$prior/banks/wait-25.json" "${runs[1]}/banks/stop-r2-train.json" "$root/banks" <<'PY'
import json
import math
from pathlib import Path
import sys
from office_nav.fusion.randomized_tasks import check_split_isolation, read_bank, write_bank
base_path, stops_path, banks = (Path(v) for v in sys.argv[1:])
base = read_bank(base_path, expected_split='train')
near = read_bank(stops_path, expected_split='train')
targets = {'near': .32, 'stop': .08, 'wait': .17, 'box': .24, 'other': .19}
def group(t):
    if t.get('recovery_band'):
        return 'near'
    if t.get('requires_clearance_window'):
        return 'wait'
    return t['family'] if t['family'] in ('stop', 'box') else 'other'
rows = [*base['tasks'], *near['tasks']]
totals = {g: sum(t['sample_weight'] for t in rows if group(t) == g) for g in targets}
if min(totals.values()) <= 0 or len({t['id'] for t in rows}) != len(rows):
    raise ValueError('PPO training manifest is missing groups or has duplicate tasks')
tasks = [dict(t, sample_weight=t['sample_weight'] * targets[group(t)] / totals[group(t)]) for t in rows]
realized = {g: sum(t['sample_weight'] for t in tasks if group(t) == g) for g in targets}
assert all(math.isclose(targets[g], realized[g]) for g in targets)
bank = {**base, 'tasks': tasks, 'stage_weights': targets}
for suite in ('stop','box','wait'):
    check_split_isolation(bank, read_bank(banks / f'{suite}-val.json', expected_split='validation'))
write_bank(banks / 'ppo-train.json', bank)
print('PPO training cases', len(tasks), 'stage weights', json.dumps(realized), flush=True)
PY
(cd "$root" && sha256sum banks/*.json > banks.sha256)

wait_pair() {
    local status=0
    wait "$1" || status=1
    wait "$2" || status=1
    return "$status"
}
train() {
    local label=$1 lr=$2
    printf '%s start PPO %s\n' "$(date -Is)" "$label"
    "$runtime" -u isaaclab_ext/train_randomized_fusion.py --headless --enable_cameras --depth-only --device cuda:0 \
        --bank "$root/banks/ppo-train.json" --goal-mode guided --parent "$initial" --freeze-sensors \
        --initial-action-std .018 --seed 6 --num-envs 64 --steps 172032 --rollout-size 10752 \
        --learning-rate "$lr" --save-first-rollout --checkpoint-every 86016 \
        --out "$root/$label" > "$root/$label.log" 2>&1
    test -s "$root/$label/result.json"
    test ! -f "$root/$label/error.txt"
    printf '%s done PPO %s\n' "$(date -Is)" "$label"
}
train ppo-lr-1e-5 .00001 & a=$!
sleep 14
train ppo-lr-3e-5 .00003 & b=$!
wait_pair "$a" "$b"

evaluate() {
    local arm=$1 steps=$2 suite=$3 goal=guided
    local label="$arm-$steps" name=final.zip
    if [[ $steps == 86016 ]]; then name=step-86016.zip; fi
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
        evaluate ppo-lr-1e-5 "$steps" "$suite" & a=$!
        evaluate ppo-lr-3e-5 "$steps" "$suite" & b=$!
        wait_pair "$a" "$b"
    done
    python3 scripts/fusion/score_stop_imitation.py "$root" > "$root/validation-through-$suite.json"
done
