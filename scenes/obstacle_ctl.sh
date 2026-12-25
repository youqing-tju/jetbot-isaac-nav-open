#!/bin/bash
# Dynamic obstacle control (environment C): pause / resume / reset [phase] / speed <m/s>
#   bash scenes/obstacle_ctl.sh pause
#   bash scenes/obstacle_ctl.sh resume
#   bash scenes/obstacle_ctl.sh reset 0.25
#   bash scenes/obstacle_ctl.sh speed 0.8
set -e
CTL="${C_OBSTACLE_CTL:-/tmp/jetbot_c_obstacle_ctl.json}"
cmd="${1:-}"
python3 - "$CTL" "$cmd" "${2:-}" <<'PY'
import json, os, sys, tempfile
ctl, cmd, arg = sys.argv[1], sys.argv[2].lower(), sys.argv[3]
data = {}
if os.path.exists(ctl):
    try:
        data = json.load(open(ctl))
    except Exception:
        data = {}
if cmd in ('pause', 'resume'):
    data['paused'] = (cmd == 'pause')
    data['command'] = cmd
elif cmd in ('reset', 'seek'):
    data['command'] = 'reset'
    data['paused'] = False
    if arg:
        data['phase'] = float(arg) % 1.0
elif cmd == 'speed':
    if not arg:
        raise SystemExit('speed requires a number, e.g. 0.8')
    data['command'] = 'set'
    data['speed'] = float(arg)
else:
    raise SystemExit('Usage: obstacle_ctl.sh pause|resume|reset [phase]|speed <m/s>')
tmp = ctl + '.tmp'
with open(tmp, 'w') as fh:
    json.dump(data, fh)
os.replace(tmp, ctl)
print('wrote', ctl, data)
PY
