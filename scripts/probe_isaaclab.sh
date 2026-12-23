#!/usr/bin/env bash
# 探测 Isaac Lab 可用性 + 训练进度
echo "== 训练进度 =="
grep -aE 'ep_rew_mean|total_timesteps' /tmp/train_2m.log | tail -2
echo "== /home/admin 下的相关目录 =="
ls /home/admin | grep -iE 'isaac|lab'
echo "== isaaclab pip 包 =="
/home/admin/isaacsim/python.sh -m pip list 2>/dev/null | grep -iE 'isaaclab|isaac' | head -10
echo "== isaaclab import 测试 =="
/home/admin/isaacsim/python.sh -c "import isaaclab; print('isaaclab OK', getattr(isaaclab, '__version__', 'unknown'))" 2>&1 | tail -1
