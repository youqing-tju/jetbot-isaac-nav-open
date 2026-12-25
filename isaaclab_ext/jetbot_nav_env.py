"""JetBot navigation environment for Isaac Lab DirectRLEnv (large-scale parallelism + GPU ray-traced LiDAR).

Differences from rl/env.py (intentional tradeoffs):
- Room geometry is baked into a single static mesh (RayCaster 2.0 supports only one mesh) with fixed obstacles;
  domain randomization varies start/goal only; obstacle randomization remains in the classic rl/env.py pipeline.
- GPU RayCaster (LidarPatternCfg) eliminates the 720-point dual-ring issue.
- Observation/action/reward semantics match the classic pipeline (69-dimensional observations, (v,w) actions, same reward names).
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

# Kinematics and task parameters match the classic pipeline
WHEEL_RADIUS = 0.03
WHEEL_BASE = 0.1125
MAX_V = 0.26
MAX_W = 2.0
GOAL_TOL = 0.25
COLLISION_DIST = 0.16
LIDAR_MAX_RANGE = 8.0
N_SCAN_BINS = 64
ROOM_BOUNDS = (-2.6, 2.6)   # Start/goal sampling range (inset from room walls)


@configclass
class JetBotNavSceneCfg(InteractiveSceneCfg):
    """One room per env: JetBot + room mesh + GPU LiDAR."""

    robot = ArticulationCfg(
        prim_path="/World/envs/env_.*/JetBot",
        spawn=sim_utils.UsdFileCfg(usd_path=JETBOT_USD),
        actuators={
            "wheels": ImplicitActuatorCfg(
                joint_names_expr=["left_wheel_joint", "right_wheel_joint"],
                effort_limit=10.0,
                velocity_limit=100.0,
                stiffness=0.0,      # Pure velocity control needs no positional stiffness
                damping=1.0e4,      # High damping = tighter velocity tracking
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
    decimation = 2                       # 30 Hz physics / 2 = 15 Hz control
    episode_length_s = 50.0
    action_space = 2
    observation_space = N_SCAN_BINS + 5  # 64 LiDAR bins + goal (3) + velocity (2)
    state_space = 0
    sim: SimulationCfg = SimulationCfg(dt=1.0 / 30.0, render_interval=decimation)
    scene: JetBotNavSceneCfg = JetBotNavSceneCfg(num_envs=64, env_spacing=7.0)


class JetBotNavEnv(DirectRLEnv):
    cfg: JetBotNavEnvCfg

    def _setup_scene(self):
        self.robot = self.scene["robot"]
        self.lidar = self.scene["lidar"]
        # Goal marker (one per env, moved on reset)
        self.goal_pos = torch.zeros((self.num_envs, 2), device=self.device)
        self.prev_dist = torch.zeros(self.num_envs, device=self.device)
        self.prev_omega = torch.zeros(self.num_envs, device=self.device)
        # Resolve wheel joint indices lazily: PhysX view is not initialized during _setup_scene,
        # so find_joints fails ('Articulation' object has no attribute '_root_physx_view').
        self._wheel_ids = None

    # ---------------- Actions ----------------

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

    # ---------------- Observations / rewards / termination ----------------

    def _scan_ranges(self) -> torch.Tensor:
        """RayCaster hits -> beam distances; invalid (no hit) assigned max_range."""
        hits = self.lidar.data.ray_hits_w          # (N, B, 3)
        sensor_pos = self.lidar.data.pos_w.unsqueeze(1)  # (N, 1, 3)
        dist = torch.linalg.norm(hits - sensor_pos, dim=2)  # (N, B)
        dist = torch.nan_to_num(dist, nan=LIDAR_MAX_RANGE)
        return torch.clamp(dist, 0.0, LIDAR_MAX_RANGE)

    def _get_observations(self):
        scan = self._scan_ranges()
        # Min-pool into 64 bins (359 beams not divisible by 64; use linspace index slices,
        # matching the classic downsample_scan semantics).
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
            8.0 * (self.prev_dist - dist)                     # Progress
            - 0.01                                            # Time
            - 0.05 * torch.abs(omega - self.prev_omega)       # Smoothness
            - 1.5 * torch.clamp(0.35 - min_scan, min=0.0)     # Unsafe distance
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

        # Random start (including heading) and goal (at least 1.5 m apart)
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

        # Write robot pose (world frame = env origin + local room coordinates)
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

        # Initialize previous state
        pos_local = start_xy
        self.prev_dist[env_ids] = torch.linalg.norm(goal_xy - pos_local, dim=1)
        self.prev_omega[env_ids] = 0.0
