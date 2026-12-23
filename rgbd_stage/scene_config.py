"""Resolve the portable RGB-D scene configuration."""

import json
import os
import sys
from pathlib import Path


REPO = Path(os.environ.get("JETBOT_REPO", Path(__file__).resolve().parents[1])).resolve()
RGB_STAGE = REPO / "rgb_stage"
for path in (str(REPO), str(RGB_STAGE)):
    if path not in sys.path:
        sys.path.insert(0, path)


def load_config():
    path = REPO / "rgbd_stage" / "scene_rgbd_config.json"
    with path.open(encoding="utf-8") as fh:
        cfg = json.load(fh)
    scene = Path(os.environ.get("JETBOT_RGBD_SCENE", cfg["scene"]))
    cfg["scene"] = str(scene if scene.is_absolute() else REPO / scene)
    return cfg
