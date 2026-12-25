#!/usr/bin/env bash
# Check Isaac Lab availability and training progress
echo "== Training progress =="
grep -aE 'ep_rew_mean|total_timesteps' /tmp/train_2m.log | tail -2
echo "== Related directories under /home/admin =="
ls /home/admin | grep -iE 'isaac|lab'
echo "== isaaclab pip packages =="
/home/admin/isaacsim/python.sh -m pip list 2>/dev/null | grep -iE 'isaaclab|isaac' | head -10
echo "== isaaclab import test =="
/home/admin/isaacsim/python.sh -c "import isaaclab; print('isaaclab OK', getattr(isaaclab, '__version__', 'unknown'))" 2>&1 | tail -1
