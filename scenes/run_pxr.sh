#!/bin/bash
# Run pure pxr scripts with Isaac Sim bundled OpenUSD libraries (no simulator).
# Same approach as factory_slam/run_pxr.sh, for scene construction scripts under scenes/.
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
