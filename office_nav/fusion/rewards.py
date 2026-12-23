"""Reward terms for the shared signed-wheel navigation contract."""

import math
from dataclasses import dataclass

from .contract import ActionContract, SuccessConfig


@dataclass(frozen=True)
class RewardWeights:
    progress: float = 5.0
    time: float = 0.02
    smoothness: float = 0.05
    heading: float = 0.10
    collision: float = 10.0
    success: float = 20.0
    risk: float = 0.20
    risk_range_m: float = 0.30


def step_reward(
    previous_action,
    action,
    prev_distance,
    distance,
    collision,
    success,
    near_goal,
    heading_error_rad,
    contract: ActionContract = ActionContract(),
    *,
    weights: RewardWeights = RewardWeights(),
) -> float:
    reward = weights.progress * (prev_distance - distance) - weights.time
    normalized_change = (
        abs(float(action[0]) - float(previous_action[0]))
        + abs(float(action[1]) - float(previous_action[1]))
    ) / (2.0 * contract.max_wheel_rad_s)
    reward -= weights.smoothness * normalized_change
    if near_goal:
        wrapped_heading = math.atan2(math.sin(heading_error_rad), math.cos(heading_error_rad))
        reward -= weights.heading * abs(wrapped_heading)
    if collision:
        reward -= weights.collision
    elif success:
        reward += weights.success
    return float(reward)


def approach_penalty(
    previous_clearance: float,
    clearance: float,
    contract: ActionContract = ActionContract(),
    *,
    weights: RewardWeights = RewardWeights(),
) -> float:
    """Penalize a decrease in real clearance while the robot approaches a box."""
    if not math.isfinite(previous_clearance) or not math.isfinite(clearance):
        return 0.0
    risk = min(1.0, max(0.0, 1.0 - clearance / weights.risk_range_m))
    travel_per_step = contract.wheel_radius_m * contract.max_wheel_rad_s / contract.control_hz
    approaching = min(1.0, max(0.0, (previous_clearance - clearance) / travel_per_step))
    return -weights.risk * risk * approaching


def terminal_speed_penalty(distance_m, heading_error_rad, linear_mps, angular_rad_s, goal_is_final, *, weight):
    """Bound the cost of excess measured speed near the final pose in randomized Lab."""
    limits = SuccessConfig()
    gate = (1.0 - distance_m / .35).clamp(0., 1.) * goal_is_final
    linear_blend = ((distance_m - limits.position_m) / (.30 - limits.position_m)).clamp(0., 1.)
    target_linear = limits.stop_linear_mps + (.15 - limits.stop_linear_mps) * linear_blend
    alignment = math.radians(limits.yaw_deg)
    turn_blend = ((heading_error_rad.abs() - alignment) / (math.radians(20.) - alignment)).clamp(0., 1.)
    target_angular = limits.stop_angular_rad_s + (.60 - limits.stop_angular_rad_s) * turn_blend
    linear_excess = (linear_mps.abs() - target_linear).clamp_min(0.) / .15
    angular_excess = (angular_rad_s.abs() - target_angular).clamp_min(0.) / .60
    excess = linear_excess.maximum(angular_excess).clamp_max(1.)
    return -weight * gate * excess.square()
