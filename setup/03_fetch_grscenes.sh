#!/bin/bash
# 按需抽取 GRScenes 单个场景（约 14 GB，不下载 23.8 GB 整包）
set -euo pipefail
source "$(dirname "$0")/env.sh"
cd "$JETBOT_REPO"

GR_DL_ROOT="$JETBOT_BASE/GRScenes"
mkdir -p "$GR_DL_ROOT"
SCENE_DIR="$GR_DL_ROOT/commercial_scenes/scenes/${JETBOT_SCENE_ID}_usd"

echo "== 1/4 场景目录"
python3 tools/grscenes_fetch.py get "commercial_scenes/scenes/${JETBOT_SCENE_ID}_usd/" -o "$GR_DL_ROOT"

echo "== 2/4 模型与材质前缀"
python3 - "$SCENE_DIR/metadata.json" > /tmp/grscenes_prefixes.txt <<'PY'
import json, sys
meta = json.load(open(sys.argv[1]))
for m in meta['models']:
    print('commercial_scenes/' + m.rsplit('/', 1)[0] + '/')
print('commercial_scenes/Materials/')
PY

echo "== 3/4 下载模型 + 材质（多线程）"
python3 tools/grscenes_fetch.py get-many --from-file /tmp/grscenes_prefixes.txt \
  -o "$GR_DL_ROOT" --jobs "${JETBOT_GRSCENES_JOBS:-24}"

echo "== 4/4 修复占位软链 + Ue4 MDL"
python3 - "$GR_DL_ROOT" <<'PY'
import os, sys
root = sys.argv[1]; base = os.path.join(root, 'commercial_scenes')
for d in os.listdir(os.path.join(base, 'scenes')):
    p = os.path.join(base, 'scenes', d)
    for name in ('models', 'Materials'):
        f = os.path.join(p, name)
        if os.path.isfile(f) and not os.path.islink(f):
            t = open(f).read().strip(); os.remove(f); os.symlink(t, f)
for dp, _, _ in os.walk(os.path.join(base, 'models')):
    f = os.path.join(dp, 'Materials')
    if os.path.isfile(f) and not os.path.islink(f):
        t = open(f).read().strip(); os.remove(f); os.symlink(t, f)
print('symlinks fixed')
PY
MATS="$JETBOT_GRSCENES/Materials"
for f in "$JETBOT_ISAAC"/kit/mdl/core/Ue4/*.mdl; do
  ln -sf "$f" "$MATS/$(basename "$f")"
done
echo "GRScenes 数据就绪：$JETBOT_GRSCENES"
