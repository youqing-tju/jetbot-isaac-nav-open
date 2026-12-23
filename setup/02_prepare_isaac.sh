#!/bin/bash
# 准备隔离的 Isaac Sim 4.5 副本、JetBot 资产、缓存目录
set -euo pipefail
source "$(dirname "$0")/env.sh"

sudo mkdir -p "$JETBOT_BASE"
sudo chown "$(id -un):$(id -gn)" "$JETBOT_BASE"

if [[ ! -x "$JETBOT_ISAAC/isaac-sim.sh" ]]; then
  : "${ISAAC_SRC:?请设置 ISAAC_SRC 指向 Isaac Sim 4.5 安装目录，例如 ISAAC_SRC=~/isaacsim-4.5}"
  echo "复制 Isaac Sim: $ISAAC_SRC -> $JETBOT_ISAAC"
  cp -a "$ISAAC_SRC" "$JETBOT_ISAAC"
fi
[[ -x "$JETBOT_ISAAC/isaac-sim.sh" ]] || { echo "Isaac Sim 副本不完整"; exit 1; }

# 资产根指向隔离目录
KIT="$JETBOT_ISAAC/apps/isaacsim.exp.base.kit"
if [[ -f "$KIT" ]]; then
  [[ -f "$KIT.bak" ]] || cp -a "$KIT" "$KIT.bak"
  sed -i "s#/home/admin/isaacsim_assets#$JETBOT_ASSETS#g; s#$HOME/isaacsim_assets#$JETBOT_ASSETS#g" "$KIT"
fi

# JetBot USD
JETBOT_DST="$JETBOT_ASSETS/Assets/Isaac/4.5/Isaac/Robots/Jetbot"
if [[ ! -d "$JETBOT_DST" ]]; then
  SRC_ASSETS="${JETBOT_SRC_ASSETS:-$HOME/isaacsim_assets}/Assets/Isaac/4.5/Isaac/Robots/Jetbot"
  [[ -d "$SRC_ASSETS" ]] || { echo "找不到 JetBot 资产：$SRC_ASSETS"; exit 1; }
  mkdir -p "$(dirname "$JETBOT_DST")"
  cp -a "$SRC_ASSETS" "$JETBOT_DST"
fi

mkdir -p "$JETBOT_DATA_HOME/data" "$JETBOT_DATA_HOME/cache"
echo "Isaac / JetBot 资产准备完成"
