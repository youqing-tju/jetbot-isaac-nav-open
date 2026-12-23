"""Build one live L+D observation and decode the policy's normalized actions."""

from __future__ import annotations

import numpy as np

from .contract import ActionContract, FusionConfig, limit_wheel_action
from .depth_history import DepthHistory
from .preprocess import ObservationHistory, bin_lidar_xy, encode_state


class FusionPolicyInput:
    def __init__(self, config: FusionConfig = FusionConfig()):
        self.config = config
        self.depth = DepthHistory(1, config)
        self.lidar = ObservationHistory(1, config)

    def observe(
        self,
        depth,
        lidar_xy,
        *,
        robot_xy,
        robot_yaw_rad,
        goal_xy,
        goal_yaw_rad,
        measured_wheel_rad_s,
        previous_wheel_rad_s,
        goal_is_final=None,
        continuous_final_bearing: bool = False,
    ) -> dict[str, np.ndarray]:
        depth = np.asarray(depth, dtype=np.float32)
        if depth.ndim == 2:
            depth = depth[..., None]
        if depth.ndim != 3 or depth.shape[-1] != 1:
            raise ValueError("Expected one depth image in meters")
        if not np.any((depth >= self.config.depth_min_m) & (depth <= self.config.depth_max_m)):
            raise ValueError("No valid pixels in the depth image")

        points = np.asarray(lidar_xy, dtype=np.float32)
        if points.ndim != 2 or points.shape[1] != 2:
            raise ValueError("Expected lidar points in the robot-local XY plane")
        distances = np.hypot(points[:, 0], points[:, 1])
        if not np.any((distances >= self.config.depth_min_m) & (distances <= self.config.depth_max_m)):
            raise ValueError("No valid lidar returns")
        scan = bin_lidar_xy(points, self.config)

        state_values = (
            *robot_xy, robot_yaw_rad, *goal_xy, goal_yaw_rad,
            *measured_wheel_rad_s, *previous_wheel_rad_s,
        )
        if len(state_values) != 10 or not np.isfinite(state_values).all():
            raise ValueError("Invalid robot or goal state")
        state = encode_state(
            goal_xy, robot_xy, robot_yaw_rad, goal_yaw_rad,
            measured_wheel_rad_s, previous_wheel_rad_s, fusion=self.config, goal_is_final=goal_is_final,
            continuous_final_bearing=continuous_final_bearing,
        )
        self.depth.append(depth)
        self.lidar.append(scan)
        return {
            "depth_history": self.depth.observation(),
            "lidar_history": self.lidar.normalized(),
            "state": state[None, ...],
        }


def wheel_targets_from_action(
    action, contract: ActionContract = ActionContract()
) -> tuple[float, float]:
    normalized = np.asarray(action, dtype=np.float32)
    if normalized.shape not in ((2,), (1, 2)) or not np.isfinite(normalized).all():
        raise ValueError(f"Invalid policy action: {action}")
    left, right = np.clip(normalized.reshape(2), -1.0, 1.0) * contract.max_wheel_rad_s
    return limit_wheel_action(float(left), float(right), contract)
