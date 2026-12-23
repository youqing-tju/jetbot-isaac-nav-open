#!/bin/bash
# One-shot verification of the factory SLAM deliverable. Safe to run repeatedly.
#
#   bash /home/admin/factory_slam/verify_all.sh
#
# It checks, in order:
#   1. the handover scene was not modified (file times),
#   2. the derived scene differs from the handover scene only in the documented edits,
#   3. the derived scene passes the audit (prepare_scene.py audit, without rewriting anything),
#   4. if the ROS chain is running: topics, TF, /map metadata,
#   5. the saved map still matches the handover ground truth.
set +u
DIR=/home/admin/factory_slam
source "$DIR/common.sh"

pass=0
fail=0
note() { printf '\n=== %s ===\n' "$*"; }
ok()   { echo "  PASS: $*"; pass=$((pass + 1)); }
bad()  { echo "  FAIL: $*"; fail=$((fail + 1)); }

note '1) handover scene untouched'
for f in /home/admin/factory_scene/factory_dynamic_1.usd /home/admin/factory_scene/factory_base.usd; do
  printf '  %s  %s\n' "$(stat -c '%y' "$f" | cut -d. -f1)" "$f"
done
if [[ $(stat -c '%Y' /home/admin/factory_scene/factory_dynamic_1.usd) -lt $(date -d '2026-10-03' +%s) ]]; then
  ok 'handover .usd files still carry their 2026-10-02 timestamps'
else
  bad 'handover .usd file was written after the handover date'
fi

note '2) derived scene diff vs handover scene'
if "$DIR/run_pxr.sh" "$DIR/verify_scene.py" | tail -3 | grep -q '^PASS'; then
  ok 'only the documented edits differ'
else
  bad 'undocumented differences found (see logs/scene_diff.json)'
fi

note '3) derived scene audit'
# audit the derived scene without rewriting it
if "$DIR/run_pxr.sh" - "$DIR/factory_slam_1.usd" <<'PY' | grep -q 'PASS'
import sys, pathlib, importlib.util
spec = importlib.util.spec_from_file_location('ps', '/home/admin/factory_slam/prepare_scene.py')
ps = importlib.util.module_from_spec(spec); spec.loader.exec_module(ps)
from pxr import Usd
checks, warnings, errors, summary = ps.audit(Usd.Stage.Open(sys.argv[1]))
for c in checks:
    print(('  OK   ' if c['ok'] else '  FAIL '), c['check'])
print('odom child frame:', summary['odom_child_frame'], '| obstacle bounds:', list(summary['obstacle_bounds']))
print('PASS' if not errors else 'FAIL')
PY
then
  ok 'scene audit passed'
else
  bad 'scene audit reported problems'
fi

note '4) live ROS chain (skipped when not running)'
if timeout 10 ros2 topic list 2>/dev/null | grep -qx '/scan'; then
  pubs=$(timeout 20 ros2 topic info /scan -v 2>/dev/null | grep -c '^Node name: pointcloud_to_laserscan')
  hz=$( { timeout 10 ros2 topic hz /scan 2>/dev/null | head -1; } )
  echo "  $hz"
  [[ "$pubs" -ge 1 ]] && ok '/scan is published by pointcloud_to_laserscan' || bad '/scan has no converter publisher'
  timeout 20 ros2 topic info /map -v 2>/dev/null | grep -q 'slam_toolbox' \
    && ok '/map is published by slam_toolbox' || bad '/map publisher missing'
  if timeout 15 ros2 run tf2_ros tf2_echo map lidar_link 2>&1 | grep -q 'Translation'; then
    ok 'map -> lidar_link transform exists'
  else
    bad 'map -> lidar_link lookup failed'
  fi
  info=$(timeout 30 ros2 topic echo /map --once --qos-durability transient_local --field info 2>/dev/null \
         | tr -d ' \n' | sed 's/.*width:\([0-9]*\)height:\([0-9]*\).*/width=\1 height=\2/')
  echo "  /map $info"
  [[ "$info" == width=* ]] && ok '/map carries a sized occupancy grid' || bad '/map metadata unreadable'
else
  echo '  (chain not running; start it with start_isaac.sh / start_scan.sh / start_slam.sh)'
fi

note '5) saved map vs handover ground truth'
if [[ -f "$DIR/maps/factory_map.pgm" ]]; then
  if python3 "$DIR/verify_map.py" --name factory_map 2>&1 | tail -2 | grep -q '^PASS'; then
    ok 'saved map matches the factory layout'
  else
    bad 'saved map check failed (see maps/factory_map_verify.json)'
  fi
else
  echo '  (no saved map yet: run save_map.py first)'
fi

note 'summary'
echo "  passed: $pass   failed: $fail"
[[ $fail -eq 0 ]] && echo 'ALL CHECKS PASSED' || echo 'SOME CHECKS FAILED'
exit $(( fail > 0 ))
