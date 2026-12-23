"""Isaac Lab DirectRLEnv 版 JetBot 导航环境（大规模并行 + GPU 光追雷达）。

与 rl/env.py 的差异（有意取舍）：
- 房间几何烘焙成单张静态网格（RayCaster 2.0 只支持单网格），障碍物位置固定，
  域随机化只随机起点/终点；障碍随机化仍由经典管线（rl/env.py）承担。
- 激光用 GPU RayCaster（LidarPatternCfg），不再有 720 点双环问题。
- 观测/动作/奖励的语义与经典管线保持一致（69 维观测 / (v,w) 动作 / 同名奖励项）。
"""

from __future__ import annotations

import math

import torch

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg
from isaaclab.envs import DirectRLEnv, DirectRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import RayCasterCfg, patterns
from isaaclab.sim import SimulationCfg
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.utils import configclass

JETBOT_USD = "/home/admin/isaacsim_assets/Assets/Isaac/4.5/Isaac/Robots/Jetbot/jetbot.usd"

# 与经典管线一致的运动学/任务参数
WHEEL_RADIUS = 0.03
WHEEL_BASE = 0.1125
MAX_V = 0.26
MAX_W = 2.0
GOAL_TOL = 0.25
COLLISION_DIST = 0.16
LIDAR_MAX_RANGE = 8.0
N_SCAN_BINS = 64
ROOM_BOUNDS = (-2.6, 2.6)   # 起点/终点采样范围（房间内壁内缩）


@configclass
class JetBotNavSceneCfg(InteractiveSceneCfg):
    """每个 env 一间房：JetBot + 房间网格 + GPU 雷达。"""

    robot = ArticulationCfg(
        prim_path="/World/envs/env_.*/JetBot",
        spawn=sim_utils.UsdFileCfg(usd_path=JETBOT_USD),
        actuators={
            "wheels": ImplicitActuatorCfg(
                joint_names_expr=["left_wheel_joint", "right_wheel_joint"],
                effort_limit=10.0,
                velocity_limit=100.0,
                stiffness=0.0,      # 纯速度控制不需要位置刚度
                damping=1.0e4,      # 高阻尼 = 速度跟踪更紧
            )
        },
    )

    lidar = RayCasterCfg(
        prim_path="/World/envs/env_.*/JetBot/chassis",
        offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 0.30)),
        attach_yaw_only=True,
        pattern_cfg=patterns.LidarPatternCfg(
            channels=1,
            vertical_fov_range=(0.0, 0.0),
            horizontal_fov_range=(0.0, 360.0),
            horizontal_res=1.0,
        ),
        max_distance=LIDAR_MAX_RANGE,
        mesh_prim_paths=["/World/Rooms"],
        debug_vis=False,
    )


@configclass
class JetBotNavEnvCfg(DirectRLEnvCfg):
    decimation = 2                       # 30Hz 物理 / 2 = 15Hz 控制
    episode_length_s = 50.0
    action_space = 2
    observation_space = N_SCAN_BINS + 5  # 64 激光分箱 + 目标(3) + 速度(2)
    state_space = 0
    sim: SimulationCfg = SimulationCfg(dt=1.0 / 30.0, render_interval=decimation)
    scene: JetBotNavSceneCfg = JetBotNavSceneCfg(num_envs=64, env_spacing=7.0)


class JetBotNavEnv(DirectRLEnv):
    cfg: JetBotNavEnvCfg

    def _setup_scene(self):
        self.robot = self.scene["robot"]
        self.lidar = self.scene["lidar"]
        # 终点标记（每个 env 一个，reset 时挪动）
        self.goal_pos = torch.zeros((self.num_envs, 2), device=self.device)
        self.prev_dist = torch.zeros(self.num_envs, device=self.device)
        self.prev_omega = torch.zeros(self.num_envs, device=self.device)
        # 轮关节索引懒解析：_setup_scene 时 physx view 尚未初始化，
        # find_joints 会炸（'Articulation' object has no attribute '_root_physx_view'）
        self._wheel_ids = None

    # ---------------- 动作 ----------------

    def _pre_physics_step(self, actions: torch.Tensor):
        self.actions = torch.clamp(actions, -1.0, 1.0)

    def _apply_action(self):
        if self._wheel_ids is None:
            self._wheel_ids, _ = self.robot.find_joints(
                ["left_wheel_joint", "right_wheel_joint"]
            )
        v = self.actions[:, 0] * MAX_V
        w = self.actions[:, 1] * MAX_W
        left = (v - w * WHEEL_BASE / 2) / WHEEL_RADIUS
        right = (v + w * WHEEL_BASE / 2) / WHEEL_RADIUS
        targets = torch.stack([left, right], dim=1)
        self.robot.set_joint_velocity_target(targets, joint_ids=self._wheel_ids)

    # ---------------- 观测 / 奖励 / 终止 ----------------

    def _scan_ranges(self) -> torch.Tensor:
        """RayCaster 命中点 -> 各束距离，无效（未命中）记 max_range。"""
        hits = self.lidar.data.ray_hits_w          # (N, B, 3)
        sensor_pos = self.lidar.data.pos_w.unsqueeze(1)  # (N, 1, 3)
        dist = torch.linalg.norm(hits - sensor_pos, dim=2)  # (N, B)
        dist = torch.nan_to_num(dist, nan=LIDAR_MAX_RANGE)
        return torch.clamp(dist, 0.0, LIDAR_MAX_RANGE)

    def _get_observations(self):
        scan = self._scan_ranges()
        # 分箱 min-pool 到 64 维（束数 359 不整除 64，用 linspace 索引切，
        # 与经典管线 downsample_scan 语义一致）
        idx = torch.linspace(0, scan.shape[1], N_SCAN_BINS + 1, device=scan.device).long()
        binned = torch.stack(
            [scan[:, idx[i]:idx[i + 1]].min(dim=1).values for i in range(N_SCAN_BINS)], dim=1
        ) / LIDAR_MAX_RANGE

        pos = self.robot.data.root_pos_w[:, :2]
        env_origins = self.scene.env_origins[:, :2]
        yaw = self.robot.data.heading_w
        delta = self.goal_pos - (pos - env_origins)
        dist = torch.linalg.norm(delta, dim=1)
        bearing = torch.atan2(delta[:, 1], delta[:, 0]) - yaw
        bearing = (bearing + math.pi) % (2 * math.pi) - math.pi

        vel_b = self.robot.data.root_lin_vel_b[:, 0]
        ang_b = self.robot.data.root_ang_vel_b[:, 2]

        obs = torch.cat(
            [
                binned,
                torch.stack(
                    [dist.clamp(max=12.0) / 12.0, torch.sin(bearing), torch.cos(bearing),
                     vel_b / MAX_V, ang_b / MAX_W],
                    dim=1,
                ),
            ],
            dim=1,
        )
        return {"policy": obs}

    def _get_rewards(self):
        pos = self.robot.data.root_pos_w[:, :2]
        env_origins = self.scene.env_origins[:, :2]
        dist = torch.linalg.norm(self.goal_pos - (pos - env_origins), dim=1)
        scan = self._scan_ranges()
        min_scan = scan.min(dim=1).values

        omega = self.robot.data.root_ang_vel_b[:, 2]
        reward = (
            8.0 * (self.prev_dist - dist)                     # 进展
            - 0.01                                            # 时间
            - 0.05 * torch.abs(omega - self.prev_omega)       # 平滑
            - 1.5 * torch.clamp(0.35 - min_scan, min=0.0)     # 危险距离
        )
        reward = torch.where(dist < GOAL_TOL, reward + 20.0, reward)
        reward = torch.where(min_scan < COLLISION_DIST, reward - 25.0, reward)

        self.prev_dist = dist
        self.prev_omega = omega
        return reward

    def _get_dones(self):
        pos = self.robot.data.root_pos_w[:, :2]
        env_origins = self.scene.env_origins[:, :2]
        dist = torch.linalg.norm(self.goal_pos - (pos - env_origins), dim=1)
        min_scan = self._scan_ranges().min(dim=1).values

        reached = dist < GOAL_TOL
        collided = min_scan < COLLISION_DIST
        timeout = self.episode_length_buf >= self.max_episode_length - 1
        return reached | collided, timeout

    # ---------------- reset ----------------

    def _reset_idx(self, env_ids):
        super()._reset_idx(env_ids)
        n = len(env_ids)
        device = self.device

        # 随机起点（含朝向）与终点（至少相距 1.5m）
        lo, hi = ROOM_BOUNDS
        start_xy = torch.rand((n, 2), device=device) * (hi - lo) + lo
        yaw = (torch.rand(n, device=device) * 2 - 1) * math.pi
        while True:
            goal_xy = torch.rand((n, 2), device=device) * (hi - lo) + lo
            ok = torch.linalg.norm(goal_xy - start_xy, dim=1) > 1.5
            if ok.all():
                break
            goal_xy[~ok] = torch.rand((int((~ok).sum()), 2), device=device) * (hi - lo) + lo

        self.goal_pos[env_ids] = goal_xy

        # 写机器人位姿（世界系 = env 原点 + 房内局部坐标）
        origins = self.scene.env_origins[env_ids]
        pos_w = origins.clone()
        pos_w[:, 0] += start_xy[:, 0]
        pos_w[:, 1] += start_xy[:, 1]
        pos_w[:, 2] = 0.0
        quat_w = torch.zeros((n, 4), device=device)
        quat_w[:, 0] = torch.cos(yaw / 2)
        quat_w[:, 3] = torch.sin(yaw / 2)
        self.robot.write_root_pose_to_sim(torch.cat([pos_w, quat_w], dim=1), env_ids=env_ids)
        self.robot.write_root_velocity_to_sim(torch.zeros((n, 6), device=device), env_ids=env_ids)

        # 初始化 prev 状态
        pos_local = start_xy
        self.prev_dist[env_ids] = torch.linalg.norm(goal_xy - pos_local, dim=1)
        self.prev_omega[env_ids] = 0.0
