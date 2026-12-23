#!/bin/bash
# 用 Isaac Sim 自带的 OpenUSD 库运行纯 pxr 脚本（不启动仿真器）。
# 与 factory_slam/run_pxr.sh 相同思路，供 scenes/ 下的场景构建脚本使用。
set -e
ISAAC="${JETBOT_ISAAC:-/home/admin/isaacsim}"
USD_LIBS=$(ls -d "$ISAAC"/extscache/omni.usd.libs-*/ 2>/dev/null | head -1)
if [[ -z "$USD_LIBS" ]]; then
  echo "omni.usd.libs not found under $ISAAC/extscache" >&2
  exit 1
fi
export PYTHONPATH="$USD_LIBS${PYTHONPATH:+:$PYTHONPATH}"
export LD_LIBRARY_PATH="$USD_LIBS/bin${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
exec python3 "$@"
