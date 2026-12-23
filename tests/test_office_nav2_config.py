from pathlib import Path

import pytest

from nav2_office.config import load_nav2_config


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "nav2_office/config/nav2_params.yaml"


def test_office_nav2_config_uses_office_frames_and_standard_action_goal():
    config = load_nav2_config(CONFIG)

    assert config["amcl"]["ros__parameters"]["base_frame_id"] == "base_link"
    assert config["amcl"]["ros__parameters"]["odom_frame_id"] == "odom"
    assert config["amcl"]["ros__parameters"]["global_frame_id"] == "map"
    assert config["local_costmap"]["local_costmap"]["ros__parameters"]["obstacle_layer"]["scan"]["topic"] == "/scan_filtered"
    assert config["controller_server"]["ros__parameters"]["general_goal_checker"]["xy_goal_tolerance"] == 0.15
    assert config["controller_server"]["ros__parameters"]["general_goal_checker"]["yaw_goal_tolerance"] == pytest.approx(0.35)
    assert config["local_costmap"]["local_costmap"]["ros__parameters"]["robot_radius"] == 0.12


def test_office_nav2_config_rejects_wrong_scan_topic(tmp_path):
    config = load_nav2_config(CONFIG)
    config["local_costmap"]["local_costmap"]["ros__parameters"]["obstacle_layer"]["scan"]["topic"] = "/scan"
    path = tmp_path / "nav2.yaml"
    import yaml
    path.write_text(yaml.safe_dump(config), encoding="utf-8")

    with pytest.raises(ValueError, match="scan_filtered"):
        load_nav2_config(path)
