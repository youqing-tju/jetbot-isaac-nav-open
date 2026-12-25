"""Reward functions: pure numpy, no Isaac Sim / ROS2 dependency, unit-testable locally.

Design principles:
- Progress toward goal is the dense primary signal;
- Collision/arrival are sparse terminal signals, larger than cumulative episode progress;
- Near-obstacle shaping penalizes hugging obstacles, but with low weight to avoid overly conservative wall avoidance;
- Smoothness penalizes angular-velocity jumps, supporting trajectory smoothness metric.
"""

from dataclasses import dataclass

import numpy as np


@dataclass
class RewardConfig:
    # v2 (2026-09-28, after 0% success): v1 standing still cost only -5/episode,
    # cheaper than collision (-25), so PPO learned not to move. New constraint: standing still/stalling must cost more than collision.
    w_progress: float = 12.0         # Reward per meter closer to goal
    goal_bonus: float = 100.0        # Arrival reward (must outweigh everything)
    collision_penalty: float = 25.0  # Collision penalty
    time_penalty: float = 0.05       # Per-step time penalty: 500 stationary steps = -25, same as collision
    danger_dist: float = 0.35        # Penalize when minimum scan distance falls below threshold
    w_danger: float = 1.5
    w_smooth: float = 0.05           # Angular-velocity jump penalty


def compute_step_reward(
    prev_dist: float,
    dist: float,
    collided: bool,
    reached: bool,
    angular_vel: float,
    prev_angular_vel: float,
    min_scan: float,
    cfg: RewardConfig = None,
):
    """Single-step reward. Return (reward, components dict); components attribute training logs."""
    cfg = cfg or RewardConfig()
    c = {}
    c["progress"] = cfg.w_progress * (prev_dist - dist)
    c["time"] = -cfg.time_penalty
    c["smooth"] = -cfg.w_smooth * abs(angular_vel - prev_angular_vel)
    c["danger"] = -cfg.w_danger * max(0.0, cfg.danger_dist - min_scan)
    c["goal"] = cfg.goal_bonus if reached else 0.0
    c["collision"] = -cfg.collision_penalty if collided else 0.0
    return float(sum(c.values())), c


def relative_goal(robot_xy, robot_yaw: float, goal_xy):
    """Goal (distance, bearing) in robot frame; bearing normalized to [-pi, pi]."""
    delta = np.asarray(goal_xy, dtype=np.float64) - np.asarray(robot_xy, dtype=np.float64)
    dist = float(np.linalg.norm(delta))
    bearing = float(np.arctan2(delta[1], delta[0]) - robot_yaw)
    bearing = (bearing + np.pi) % (2 * np.pi) - np.pi
    return dist, bearing


def downsample_scan(scan, n_bins: int = 64, max_range: float = 8.0) -> np.ndarray:
    """360 LiDAR beams -> n_bins bins (minimum per bin), normalized to [0, 1].

    Must match implementation in jetbot_rl_controller/observation.py
    (same observation definitions for training and deployment).
    """
    scan = np.asarray(scan, dtype=np.float32)
    n_bins = min(n_bins, len(scan))
    idx = np.linspace(0, len(scan), n_bins + 1).astype(int)
    binned = np.array([scan[idx[i]:idx[i + 1]].min() for i in range(n_bins)], dtype=np.float32)
    return np.clip(binned, 0.0, max_range) / max_range


def build_observation(
    scan,
    robot_xy,
    robot_yaw: float,
    goal_xy,
    linear_vel: float,
    angular_vel: float,
    max_linear: float = 0.26,
    max_angular: float = 2.0,
    max_goal_dist: float = 12.0,
) -> np.ndarray:
    """Policy observation vector: 64 LiDAR dims + goal (normalized distance, sin, cos) + normalized velocity; 69 total."""
    dist, bearing = relative_goal(robot_xy, robot_yaw, goal_xy)
    obs = np.concatenate(
        [
            downsample_scan(scan),
            [min(dist, max_goal_dist) / max_goal_dist, np.sin(bearing), np.cos(bearing)],
            [linear_vel / max_linear, angular_vel / max_angular],
        ]
    ).astype(np.float32)
    return obs
