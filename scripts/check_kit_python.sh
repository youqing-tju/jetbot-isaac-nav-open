#!/usr/bin/env bash
# Isaac Sim kit python 环境体检
/home/admin/isaacsim/python.sh -m pip show numpy 2>/dev/null | grep -E '^Version'
/home/admin/isaacsim/python.sh -m pip list 2>/dev/null | grep -iE '^(torch|stable|gymnasium|isaaclab|scipy|numpy)'
echo "--- 无效分发目录（中断的安装残留）---"
ls /home/admin/isaacsim/kit/python/lib/python3.10/site-packages/ | grep -E '^-' || echo "无"
