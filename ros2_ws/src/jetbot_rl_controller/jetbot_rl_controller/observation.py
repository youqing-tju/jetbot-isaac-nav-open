"""观测构建——必须与 rl/rewards.py 中的 downsample_scan / build_observation 保持一致。

为什么复制一份而不是 import：训练跑在 Isaac Sim 的 Python 3.11 里，
本节点跑在系统 ROS2 的 Python 3.10 里，两个解释器不共享包路径。
tests/test_obs_parity.py 锁住两边行为一致。
"""

import numpy as np

N_BINS = 64
MAX_RANGE = 8.0
MAX_LINEAR = 0.26
MAX_ANGULAR = 2.0
MAX_GOAL_DIST = 12.0


def downsample_scan(scan, n_bins=N_BINS, max_range=MAX_RANGE):
    scan = np.asarray(scan, dtype=np.float32)
    n_bins = min(n_bins, len(scan))
    idx = np.linspace(0, len(scan), n_bins + 1).astype(int)
    binned = np.array([scan[idx[i]:idx[i + 1]].min() for i in range(n_bins)], dtype=np.float32)
    return np.clip(binned, 0.0, max_range) / max_range


def build_observation(scan, robot_xy, robot_yaw, goal_xy, linear_vel, angular_vel):
    delta = np.asarray(goal_xy, dtype=np.float64) - np.asarray(robot_xy, dtype=np.float64)
    dist = float(np.linalg.norm(delta))
    bearing = float(np.arctan2(delta[1], delta[0]) - robot_yaw)
    bearing = (bearing + np.pi) % (2 * np.pi) - np.pi
    obs = np.concatenate(
        [
            downsample_scan(scan),
            [min(dist, MAX_GOAL_DIST) / MAX_GOAL_DIST, np.sin(bearing), np.cos(bearing)],
            [linear_vel / MAX_LINEAR, angular_vel / MAX_ANGULAR],
        ]
    ).astype(np.float32)
    return obs
