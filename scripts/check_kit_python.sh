#!/usr/bin/env bash
# Isaac Sim kit Python environment check
/home/admin/isaacsim/python.sh -m pip show numpy 2>/dev/null | grep -E '^Version'
/home/admin/isaacsim/python.sh -m pip list 2>/dev/null | grep -iE '^(torch|stable|gymnasium|isaaclab|scipy|numpy)'
echo "--- Invalid distribution directories (interrupted install remnants)---"
ls /home/admin/isaacsim/kit/python/lib/python3.10/site-packages/ | grep -E '^-' || echo "None"
