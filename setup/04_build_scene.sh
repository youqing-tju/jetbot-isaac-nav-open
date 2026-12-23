#!/bin/bash
# 由 GRScenes 数据生成 c_office 全量 / 轻量场景
set -euo pipefail
source "$(dirname "$0")/env.sh"
cd "$JETBOT_REPO"
export JETBOT_GRSCENES JETBOT_ASSETS JETBOT_REPO JETBOT_ISAAC

echo "== 全量场景"
bash scenes/run_pxr.sh scenes/build_c_env.py \
  --out scenes/c_office_v1.usd --report scenes/c_office_build_report.json

echo "== 轻量场景"
bash scenes/run_pxr.sh scenes/build_c_env.py --lite \
  --out scenes/c_office_lite.usd --report scenes/c_office_lite_report.json

echo "完成：scenes/c_office_v1.usd, scenes/c_office_lite.usd"
