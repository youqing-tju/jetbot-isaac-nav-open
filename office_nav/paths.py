"""Source and mutable runtime locations; no hardcoded teammate source tree."""
import os
from pathlib import Path

REPO=Path(os.environ.get('JETBOT_REPO',Path(__file__).resolve().parents[1])).resolve()
PACKAGE=REPO/'office_nav'
_legacy_data=Path('/home/admin/jetbot-student3')
_default_data=_legacy_data if _legacy_data.is_dir() else REPO/'runs'/'office'
DATA_ROOT=Path(os.environ.get('JETBOT_OFFICE_DATA',_default_data)).resolve()
RUNTIME_DIR=DATA_ROOT/'runtime_v2'
DEPLOY_SCENE=Path(os.environ.get('C_SCENE',PACKAGE/'scenes'/'office_controlled.usda')).resolve()
