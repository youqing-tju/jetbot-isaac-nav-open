"""Versioned action, observation, and terminal-success conventions."""

from dataclasses import dataclass
from typing import Mapping


TERMINAL_BEARING_RADIUS_M = 0.12


@dataclass(frozen=True)
class ActionContract:
    wheel_radius_m: float = 0.0335
    wheel_track_m: float = 0.0934
    max_wheel_rad_s: float = 8.0
    max_reverse_mps: float = 0.15
    control_hz: float = 10.0


@dataclass(frozen=True)
class SuccessConfig:
    position_m: float = 0.03
    yaw_deg: float = 2.0
    stop_linear_mps: float = 0.01
    stop_angular_rad_s: float = 0.02
    hold_s: float = 0.5


@dataclass(frozen=True)
class FusionConfig:
    image_width: int = 160
    image_height: int = 120
    depth_min_m: float = 0.05
    depth_max_m: float = 12.0
    lidar_bins: int = 360
    lidar_history: int = 4


def wheel_to_body(
    left: float, right: float, contract: ActionContract
) -> tuple[float, float]:
    """Convert signed wheel angular speeds to body forward/yaw speeds."""
    linear = contract.wheel_radius_m * (left + right) / 2.0
    angular = contract.wheel_radius_m * (right - left) / contract.wheel_track_m
    return linear, angular


def limit_wheel_action(
    left: float, right: float, contract: ActionContract
) -> tuple[float, float]:
    """Cap reverse body speed while preserving the requested curvature."""
    linear, _ = wheel_to_body(left, right, contract)
    if linear < -contract.max_reverse_mps:
        scale = contract.max_reverse_mps / abs(linear)
        return left * scale, right * scale
    return left, right


def within_stop_tolerance(sample: Mapping[str, float], cfg: SuccessConfig) -> bool:
    """Check the position, heading, and stop-speed tolerances on one sample."""
    return all(
        (
            sample["position_error_m"] <= cfg.position_m,
            abs(sample["yaw_error_deg"]) <= cfg.yaw_deg,
            abs(sample["linear_mps"]) <= cfg.stop_linear_mps,
            abs(sample["angular_rad_s"]) <= cfg.stop_angular_rad_s,
        )
    )


def evaluate_success(sample: Mapping[str, float], cfg: SuccessConfig) -> bool:
    """Return true only when pose, stop speeds, and hold time all pass."""
    return within_stop_tolerance(sample, cfg) and sample["hold_s"] >= cfg.hold_s
