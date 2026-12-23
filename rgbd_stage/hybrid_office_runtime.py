"""Exact local-obstacle takeover rules for Office mode B."""

from __future__ import annotations

from office_nav.fusion.contract import ActionContract
from office_nav.fusion.policy_io import wheel_targets_from_action


ACTION = ActionContract()


APPROACH_M = {"cart": 2.2, "box": 1.6}
RELEASE_M = {"cart": 0.9, "box": 0.8}
LATERAL_MARGIN_M = 0.45


def _in_lateral_band(xy, gate):
    lateral = 1 - gate["axis"]
    low, high = gate["lateral"]
    return low - LATERAL_MARGIN_M <= xy[lateral] <= high + LATERAL_MARGIN_M


def takeover_active(task, xy, passes, progress=0.0):
    for name, gate in task["gates"].items():
        if not _in_lateral_band(xy, gate):
            continue
        axis = gate["axis"]
        direction = gate["direction"]
        plane = gate["plane"]
        if name in passes:
            beyond = (xy[axis] - plane) * direction
            if -0.05 <= beyond <= RELEASE_M[name]:
                return True
            continue
        ahead = (plane - xy[axis]) * direction
        if -0.05 <= ahead <= APPROACH_M[name]:
            return True
    return False


def select_hybrid_wheels(model, observation, task, xy, passes, progress, nav2_wheels):
    if not takeover_active(task, xy, passes, progress):
        return nav2_wheels, "nav2"
    action, _ = model.predict(observation, deterministic=True)
    return wheel_targets_from_action(action, ACTION), "ppo"
