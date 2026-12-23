#!/usr/bin/env bash
set -euo pipefail

root=$(realpath "$1")
r1=$(realpath "$2")
prior=$(realpath "$3")
parent=$4
runtime=${JETBOT_SIM_PYTHON:-/home/admin/isaacsim/python.sh}
cd "$root/source"
export PYTHONPATH="$PWD" PYTHONUTF8=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
status_file="$root/campaign.exit"
trap 'status=$?; printf "%s status=%s\n" "$(date -Is)" "$status" > "$status_file"' EXIT

printf '%s waiting for round 1 evaluation\n' "$(date -Is)"
while [[ ! -s "$r1/campaign.exit" ]]; do
    kill -0 "$(cat "$r1/campaign.pid")" 2>/dev/null || exit 1
    sleep 10
done
grep -q ' status=0$' "$r1/campaign.exit"
mkdir -p "$root/banks" "$root/eval"
cp "$r1"/banks/{box,stop,wait}-val.json "$r1/banks/box-train.json" "$root/banks/"

python3 - "$r1" "$root" <<'PY'
import json
from pathlib import Path
import sys

r1, root = (Path(arg) for arg in sys.argv[1:])
scores = json.loads((r1 / 'validation-through-wait.json').read_text())
if len(scores) != 4 or any(set(suites) != {'box', 'stop', 'wait'} for suites in scores.values()):
    raise ValueError('Round 1 has incomplete case coverage')
def rank(suites):
    return (suites['wait']['passes'], -suites['box']['collision'],
            suites['box']['safe_arrival_within_30cm'], suites['stop']['success'])
label = max(scores, key=lambda name: rank(scores[name]))
mode, updates = label.rsplit('-', 1)
path = r1 / f'fit-{mode}' / f'update-{updates}.zip'
selection = {'label': label, 'scores': scores[label], 'checkpoint': str(path)}
(root / 'selected-parent.json').write_text(json.dumps(selection, indent=2) + '\n')
(root / 'selected-parent.txt').write_text(str(path) + '\n' + mode + '\n')
print('round 2 initialization', label, rank(scores[label]), flush=True)
PY
mapfile -t selected < "$root/selected-parent.txt"
initial=${selected[0]}
previous_box_replay="$r1/${selected[1]}"
sha256sum "$parent" "$initial" > "$root/inputs.sha256"

"$runtime" -u - "$prior/banks/wait-25.json" "$root/banks/stop-r2-train.json" <<'PY'
import sys
from pathlib import Path
from office_nav.fusion.randomized_tasks import read_bank, write_bank
from office_nav.fusion.recovery_experiments import near_stop_bank
base = read_bank(Path(sys.argv[1]), expected_split='train')
bank = near_stop_bank(base, seed=2783, per_band=72)
for task in bank['tasks']:
    task['id'] = task['id'].replace('train-recovery-stop-', 'train-joint-r2-stop-', 1)
write_bank(Path(sys.argv[2]), bank)
PY
(cd "$root" && sha256sum banks/*.json > banks.sha256)
printf '%s start separate stall and box reference captures\n' "$(date -Is)"

"$runtime" -u isaaclab_ext/collect_stop_imitation.py --headless --enable_cameras --device cuda:0 \
    --num-envs 48 --kind reference --bank "$root/banks/stop-r2-train.json" --parent "$parent" \
    --roll-in "$initial" --roll-in-to-stall --minimum-turn .26 --stride 1 --max-ticks 160 \
    --seed 417 --out "$root/stop-stall" > "$root/stop-stall.log" 2>&1 &
stop_pid=$!
"$runtime" -u isaaclab_ext/collect_stop_imitation.py --headless --enable_cameras --device cuda:0 \
    --num-envs 48 --kind retention --require-safe-arrival --box-path-reference \
    --bank "$root/banks/box-train.json" --parent "$parent" --stride 5 --max-ticks 720 --per-group 22 \
    --seed 416 --out "$root/box-geometry" > "$root/box-geometry.log" 2>&1 &
box_pid=$!
printf '%s %s\n' "$stop_pid" "$box_pid" > "$root/capture.pids"
wait "$stop_pid" || {
    test -s "$root/stop-stall/episodes.json"
    grep -q 'Missing usable demonstrations or successful dwell frames' "$root/stop-stall/error.txt"
    printf '%s stall capture had no passing corrective data\n' "$(date -Is)"
}
wait "$box_pid"

"$runtime" -u - "$r1/stop-preservation" "$root/stop-stall" "$root/combined-reference" <<'PY'
import json
from pathlib import Path
import sys
import numpy as np
from office_nav.fusion.release import sha256_file, write_json_atomic
preservation, stall, output = (Path(arg) for arg in sys.argv[1:])
sources = [preservation, stall] if (stall / 'result.json').is_file() else [preservation]
reports = []
columns = []
for source in sources:
    report = json.loads((source / 'result.json').read_text())
    data = source / 'replay.npz'
    if (report['split'], report['kind'], report['replay_sha256']) != ('train', 'reference', sha256_file(data)):
        raise ValueError(f'Invalid stop replay provenance: {source}')
    if reports and any(reports[0][key] != report[key] for key in ('parent_sha256', 'continuous_final_bearing')):
        raise ValueError('Incompatible stop replay encoder')
    reports.append(report)
    with np.load(data, allow_pickle=False) as replay:
        columns.append({key: replay[key] for key in ('state', 'features', 'action', 'dwell', 'task_id')})
combined = {key: np.concatenate([data[key] for data in columns]) for key in columns[0]}
output.mkdir()
archive = output / 'replay.npz'
np.savez_compressed(archive, **combined)
write_json_atomic(output / 'result.json', {
    **{key: reports[0][key] for key in ('split', 'kind', 'parent_sha256', 'continuous_final_bearing')},
    'samples': len(combined['state']), 'dwell_samples': int(combined['dwell'].sum()),
    'successful_cases': sum(r['demonstrated_cases'] for r in reports), 'replay_sha256': sha256_file(archive),
    'sources': [{key: r[key] for key in ('bank_sha256', 'replay_sha256', 'demonstrated_cases', 'samples')} for r in reports],
})
PY

wait_pair() {
    local status=0
    wait "$1" || status=1
    wait "$2" || status=1
    return "$status"
}

fit_arm() {
    local label=$1
    shift
    "$runtime" -u isaaclab_ext/fit_stop_imitation.py --parent "$parent" \
        --reference "$prior/reference" --retention "$prior/retention" \
        --initialize "$initial" --recovery-reference "$root/combined-reference" \
        --extra-retention-batch 96 --retention-weight 12 --goal-relabel-weight 10 --minimum-turn .26 \
        --updates 4000 --save-every 2000 --learning-rate .00010 --seed 419 --threads 4 \
        --out "$root/fit-$label" "$@" > "$root/fit-$label.log" 2>&1
}
printf '%s start matched replay-source fits\n' "$(date -Is)"
fit_arm previous --extra-retention "$previous_box_replay" --extra-retention-tasks "$r1/matched-train-routes.json" &
a=$!
fit_arm geometry --extra-retention "$root/box-geometry" & b=$!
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
    evaluate previous "$suite" & a=$!
    evaluate geometry "$suite" & b=$!
    wait_pair "$a" "$b"
    python3 scripts/fusion/score_stop_imitation.py "$root" > "$root/validation-through-$suite.json"
done
