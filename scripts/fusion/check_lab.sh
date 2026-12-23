#!/bin/bash
# Run only the short two-environment RGB-D Lab contract check.
set -e
REPO="${JETBOT_REPO:-$(cd "$(dirname "$0")/../.." && pwd)}"
LAB_PYTHON="${LAB_PYTHON:-/home/admin/isaacsim/python.sh}"
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
cd "$REPO"
"$LAB_PYTHON" isaaclab_ext/office_fusion_env.py \
  --num-envs 2 --steps 20 --headless --enable_cameras \
  --out runs/fusion/lab_smoke.json "$@"
python3 -m office_nav.checks.check_fusion_lab --report runs/fusion/lab_smoke.json
