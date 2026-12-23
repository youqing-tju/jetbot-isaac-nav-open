import numpy as np
import pytest

from office_nav.fusion.contract import ActionContract
from office_nav.fusion.policy_io import wheel_targets_from_action
from rgbd_stage.hybrid_office_runtime import select_hybrid_wheels, takeover_active


ACTION = ActionContract()


TASK = {
    "gates": {
        "cart": {"axis": 1, "direction": 1, "plane": -7.1, "lateral": [-3.9, -2.52]},
        "box": {"axis": 1, "direction": 1, "plane": -4.64, "lateral": [-3.9, -2.52]},
    }
}


def test_takeover_activates_only_inside_local_obstacle_zone():
    assert takeover_active(TASK, [-3.3, -9.0], {}) is True
    assert takeover_active(TASK, [-3.3, -11.0], {}) is False
    assert takeover_active(TASK, [0.0, -9.0], {}) is False


def test_takeover_remains_active_until_clear_of_passed_gate():
    assert takeover_active(TASK, [-3.3, -6.7], {"cart": 1.0}) is True
    assert takeover_active(TASK, [-3.3, -4.0], {"cart": 1.0}) is False


def test_select_hybrid_wheels_switches_between_nav2_and_ppo():
    class Model:
        def predict(self, observation, deterministic):
            assert deterministic is True
            return np.array([1.0, -1.0], dtype=np.float32), None

    observation = object()
    nav2_wheels = (1.0, 1.0)
    wheels, source = select_hybrid_wheels(
        Model(), observation, TASK, [-3.3, -11.0], {}, 0.0, nav2_wheels,
    )
    assert wheels == nav2_wheels
    assert source == "nav2"

    wheels, source = select_hybrid_wheels(
        Model(), observation, TASK, [-3.3, -9.0], {}, 0.0, nav2_wheels,
    )
    assert source == "ppo"
    assert wheels == pytest.approx(wheel_targets_from_action([1.0, -1.0], ACTION))
