#!/bin/bash
# Generate full/lightweight c_office scenes from GRScenes data.
set -euo pipefail
source "$(dirname "$0")/env.sh"
cd "$JETBOT_REPO"
export JETBOT_GRSCENES JETBOT_ASSETS JETBOT_REPO JETBOT_ISAAC

echo "== Full scene"
bash scenes/run_pxr.sh scenes/build_c_env.py \
  --out scenes/c_office_v1.usd --report scenes/c_office_build_report.json

echo "== Lightweight scene"
bash scenes/run_pxr.sh scenes/build_c_env.py --lite \
  --out scenes/c_office_lite.usd --report scenes/c_office_lite_report.json

echo "Completed: scenes/c_office_v1.usd, scenes/c_office_lite.usd"
