#!/bin/bash
# Run a plain-pxr (OpenUSD) script against the USD libraries shipped with Isaac Sim 4.5,
# without booting the full simulator. Used by prepare_scene.py for scene inspection/derivation.
set -e
USD_LIBS=$(ls -d /home/admin/isaacsim/extscache/omni.usd.libs-*/ 2>/dev/null | head -1)
if [[ -z "$USD_LIBS" ]]; then
  echo 'omni.usd.libs not found under /home/admin/isaacsim/extscache' >&2
  exit 1
fi
export PYTHONPATH="$USD_LIBS${PYTHONPATH:+:$PYTHONPATH}"
export LD_LIBRARY_PATH="$USD_LIBS/bin${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
exec python3 "$@"
