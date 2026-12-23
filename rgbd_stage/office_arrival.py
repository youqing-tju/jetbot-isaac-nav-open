"""Shared goal measurements at the Office control rate."""

import math

from office_nav.fusion.contract import SuccessConfig, within_stop_tolerance


def measure_arrival(sample, previous, elapsed_s, goal_xy, goal_yaw_rad, cfg: SuccessConfig):
    """Measure planar travel over a control tick and retain the raw PhysX speed."""
    sample["position_error_m"] = math.dist(sample["xy"], goal_xy)
    sample["yaw_error_deg"] = math.degrees(math.remainder(goal_yaw_rad - sample["yaw_rad"], math.tau))
    sample["physx_linear_mps"] = sample["linear_mps"]
    sample["hold_s"] = 0.0
    if previous is None or elapsed_s <= 0.0:
        return
    sample["linear_mps"] = math.dist(sample["xy"], previous["xy"]) / elapsed_s
    if within_stop_tolerance(sample, cfg):
        sample["hold_s"] = previous["hold_s"] + elapsed_s
