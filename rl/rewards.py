"""奖励函数：纯 numpy，不依赖 Isaac Sim / ROS2，本地可单测。

设计原则：
- 进展奖励（向目标靠近）是稠密主信号；
- 碰撞 / 到达是稀疏终端信号，量级要压过进展项的整局累计；
- 危险距离整形给"贴着障碍走"负梯度，但权重小，避免学出"离墙越远越好"的保守策略；
- 平滑项惩罚角速度突变，为"轨迹平滑度"指标服务。
"""

from dataclasses import dataclass

import numpy as np


@dataclass
class RewardConfig:
    # v2（2026-09-28，0% 成功率后的教训）：v1 里"原地不动"只亏 -5/局，
    # 比撞车 -25 划算，PPO 学成了站桩。新约束：静止/拖延必须比撞车更亏。
    w_progress: float = 12.0         # 每靠近目标 1m 的奖励
    goal_bonus: float = 100.0        # 到达奖励（必须压过一切）
    collision_penalty: float = 25.0  # 碰撞惩罚（扣分）
    time_penalty: float = 0.05       # 每步时间惩罚：站桩 500 步 = -25，和撞车一样亏
    danger_dist: float = 0.35        # 激光最小距离低于此值开始惩罚
    w_danger: float = 1.5
    w_smooth: float = 0.05           # 角速度突变惩罚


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
    """单步奖励。返回 (reward, components dict) —— components 用于训练日志归因。"""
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
    """目标在机器人本体坐标系下的 (距离, 方位角)。方位角归一化到 [-pi, pi]。"""
    delta = np.asarray(goal_xy, dtype=np.float64) - np.asarray(robot_xy, dtype=np.float64)
    dist = float(np.linalg.norm(delta))
    bearing = float(np.arctan2(delta[1], delta[0]) - robot_yaw)
    bearing = (bearing + np.pi) % (2 * np.pi) - np.pi
    return dist, bearing


def downsample_scan(scan, n_bins: int = 64, max_range: float = 8.0) -> np.ndarray:
    """360 束激光 -> n_bins 个分箱（每箱取最小值），归一化到 [0, 1]。

    与 jetbot_rl_controller/observation.py 中的实现必须保持一致
    （训练与部署用同一套观测定义）。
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
    """策略观测向量：64 维激光 + 目标(距离归一, sin, cos) + 速度(归一)。共 69 维。"""
    dist, bearing = relative_goal(robot_xy, robot_yaw, goal_xy)
    obs = np.concatenate(
        [
            downsample_scan(scan),
            [min(dist, max_goal_dist) / max_goal_dist, np.sin(bearing), np.cos(bearing)],
            [linear_vel / max_linear, angular_vel / max_angular],
        ]
    ).astype(np.float32)
    return obs
