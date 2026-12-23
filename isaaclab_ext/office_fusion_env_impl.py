"""Parallel Isaac Lab depth/lidar navigation with signed JetBot wheel commands."""

from __future__ import annotations

import math
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg, RigidObjectCfg
from isaaclab.envs import DirectRLEnv, DirectRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg, RayCasterCfg, TiledCameraCfg, patterns
from isaaclab.sim import SimulationCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_apply

from isaaclab_ext.make_fusion_mesh import (
    ENV_SPACING,
    ROOM_HALF_X,
    ROOM_HALF_Y,
    WALL_T,
    build_fusion_room_prim,
)
from office_nav.fusion.contract import ActionContract, FusionConfig, SuccessConfig
from office_nav.fusion.geometry import (
    box_circle_clearance,
    box_circle_collision,
    ray_aabb_distances,
)
from office_nav.fusion.joint_rewards import (
    JointRolloutCounts,
    PASS_MARGIN_M,
    PASS_REWARD,
    box_pass_projection,
    crossed_for_pass,
    risk_penalty,
)
from office_nav.fusion.rewards import RewardWeights, terminal_speed_penalty
from office_nav.fusion.tasks import (
    CART_CYCLE_S, JOINT_TRAIN_FAMILIES, load_tasks, localize_task, sequential_task_indices,
)
from office_nav.fusion.torch_preprocess import (
    TorchDepthHistory,
    TorchObservationHistory,
    encode_state,
    limit_wheel_action,
)


REPO = Path(__file__).resolve().parents[1]
JETBOT_USD = "/home/admin/isaacsim_assets/Assets/Isaac/4.5/Isaac/Robots/Jetbot/jetbot.usd"
ROBOT_RADIUS = 0.12
BASE_OBSTACLE_SIZE = (0.28, 0.28, 0.12)


def lidar_360_pattern(cfg, device):
    angles = torch.linspace(-math.pi, math.pi, 361, device=device)[:-1]
    directions = torch.stack(
        [torch.cos(angles), torch.sin(angles), torch.zeros_like(angles)], dim=-1
    )
    return torch.zeros_like(directions), directions


def _kinematic_box(size, color, collision=True):
    return sim_utils.CuboidCfg(
        size=size,
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=color),
        rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),
        collision_props=sim_utils.CollisionPropertiesCfg() if collision else None,
        activate_contact_sensors=collision,
    )


@configclass
class OfficeFusionSceneCfg(InteractiveSceneCfg):
    robot = ArticulationCfg(
        prim_path="/World/envs/env_.*/JetBot",
        spawn=sim_utils.UsdFileCfg(usd_path=JETBOT_USD, activate_contact_sensors=True),
        init_state=ArticulationCfg.InitialStateCfg(pos=(0.0, 0.0, 0.04)),
        actuators={
            "wheels": ImplicitActuatorCfg(
                joint_names_expr=["left_wheel_joint", "right_wheel_joint"],
                effort_limit_sim=10.0,
                velocity_limit_sim=8.0,
                stiffness=0.0,
                damping=1.0e4,
            )
        },
    )
    camera = TiledCameraCfg(
        prim_path="/World/envs/env_.*/JetBot/chassis/front_rgb",
        offset=TiledCameraCfg.OffsetCfg(
            pos=(0.09, 0.0, 0.21),
            rot=(math.cos(math.radians(2.5)), 0.0, math.sin(math.radians(2.5)), 0.0),
            convention="world",
        ),
        data_types=["rgb", "depth"],
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=16.0,
            horizontal_aperture=20.955,
            vertical_aperture=15.716,
            clipping_range=(0.05, 12.0),
        ),
        width=160,
        height=120,
        update_period=0.1,
        depth_clipping_behavior="none",
    )
    lidar = RayCasterCfg(
        prim_path="/World/envs/env_.*/JetBot/chassis",
        offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 0.16)),
        attach_yaw_only=False,
        pattern_cfg=patterns.PatternBaseCfg(func=lidar_360_pattern),
        max_distance=12.0,
        mesh_prim_paths=["/World/FusionRooms"],
        update_period=0.1,
        debug_vis=False,
    )
    cart = RigidObjectCfg(
        prim_path="/World/envs/env_.*/Cart",
        spawn=_kinematic_box((0.62, 0.42, 0.96), (0.65, 0.65, 0.68)),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(3.19, 0.70, 0.48)),
    )
    obstacle = RigidObjectCfg(
        prim_path="/World/envs/env_.*/TaskObstacle",
        # Runtime USD scaling cannot rebuild a shape registered in the PhysX tensor view.
        # This visual rigid body uses the exact analytic box collision and clearance below.
        spawn=_kinematic_box(BASE_OBSTACLE_SIZE, (0.80, 0.28, 0.12), collision=False),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.81, 0.06)),
    )
    contact_chassis = ContactSensorCfg(
        prim_path="/World/envs/env_.*/JetBot/chassis",
        filter_prim_paths_expr=[
            "/World/envs/env_.*/Cart",
            "/World/envs/env_.*/TaskObstacle",
        ],
        track_air_time=True,
        update_period=0.1,
        debug_vis=False,
    )
    contact_left = ContactSensorCfg(
        prim_path="/World/envs/env_.*/JetBot/left_wheel",
        filter_prim_paths_expr=[
            "/World/envs/env_.*/Cart",
            "/World/envs/env_.*/TaskObstacle",
        ],
        track_air_time=True,
        update_period=0.1,
        debug_vis=False,
    )
    contact_right = ContactSensorCfg(
        prim_path="/World/envs/env_.*/JetBot/right_wheel",
        filter_prim_paths_expr=[
            "/World/envs/env_.*/Cart",
            "/World/envs/env_.*/TaskObstacle",
        ],
        track_air_time=True,
        update_period=0.1,
        debug_vis=False,
    )


@configclass
class OfficeFusionEnvCfg(DirectRLEnvCfg):
    decimation = 3
    episode_length_s = 240.0
    action_space = gym.spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)
    observation_space = {
        "depth_history": [4, 2, 120, 160],
        "lidar_history": [4, 360],
        "state": [9],
    }
    state_space = 0
    sim: SimulationCfg = SimulationCfg(dt=1.0 / 30.0, render_interval=decimation)
    scene: OfficeFusionSceneCfg = OfficeFusionSceneCfg(
        num_envs=2, env_spacing=ENV_SPACING, replicate_physics=True
    )
    task_file = str(REPO / "office_nav/configs/fusion/train.json")
    fixed_task_index = -1
    sequential_tasks = False
    near_goal_m = 0.12
    joint_avoidance = False
    capture_terminal_depth = False
    joint_initial_rollout = 0
    randomized_split = None
    randomized_layout = None
    goal_mode = "guided"
    terminal_speed_weight: float = 0.0
    smoothness_weight: float = RewardWeights().smoothness
    box_risk_weight: float = 0.0
    box_risk_range_m: float = RewardWeights().risk_range_m
    continuous_final_bearing: bool = False


class OfficeFusionEnv(DirectRLEnv):
    cfg: OfficeFusionEnvCfg

    def __init__(self, cfg: OfficeFusionEnvCfg, render_mode=None, **kwargs):
        import omni.usd

        self.scenarios = None
        if cfg.randomized_split is not None:
            from office_nav.fusion.lab_scenarios import LabScenarios
            from office_nav.fusion.randomized_tasks import read_bank

            if cfg.joint_avoidance or cfg.goal_mode not in {"guided", "final"}:
                raise ValueError("Randomized scenarios require guided or final goals")
            bank = read_bank(cfg.task_file, expected_split=cfg.randomized_split)
            self.scenarios = LabScenarios(
                bank, cfg.scene.num_envs, seed=cfg.seed, device=cfg.sim.device,
                layout=cfg.randomized_layout,
            )
            cfg.observation_space = {**cfg.observation_space, "state": [10]}
            cfg.rerender_on_reset = True
        stage = omni.usd.get_context().get_stage()
        existing_mesh = stage.GetPrimAtPath("/World/FusionRooms").IsValid()
        if existing_mesh and self.scenarios is not None:
            raise RuntimeError("Randomized layouts require a fresh Lab stage")
        if not existing_mesh:
            build_fusion_room_prim(
                stage, cfg.scene.num_envs, cfg.scene.env_spacing,
                slot_walls=self.scenarios.slot_walls if self.scenarios is not None else None,
            )
        if cfg.joint_avoidance:
            cfg.rerender_on_reset = True
        super().__init__(cfg, render_mode, **kwargs)

    def _setup_scene(self):
        self.robot = self.scene["robot"]
        self.camera = self.scene["camera"]
        self.lidar = self.scene["lidar"]
        self.cart = self.scene["cart"]
        self.obstacle = self.scene["obstacle"]
        self.contact_sensors = [
            self.scene["contact_chassis"],
            self.scene["contact_left"],
            self.scene["contact_right"],
        ]
        light_cfg = sim_utils.DomeLightCfg(intensity=1800.0, color=(0.85, 0.85, 0.85))
        light_cfg.func("/World/FusionLight", light_cfg)
        self._wheel_ids = None
        self._action = ActionContract()
        self._fusion = FusionConfig()
        self._success_cfg = SuccessConfig()
        self._tasks = (load_tasks(self.cfg.task_file) if self.scenarios is None else self.scenarios.tasks)
        self._task_weights = torch.tensor(
            [task.sample_weight for task in self._tasks] if self.scenarios is None else [], device=self.device
        )
        self._phase_rng = np.random.default_rng(self.cfg.seed)
        self._task_rng = None
        if self.cfg.joint_avoidance:
            task_seed, phase_seed = np.random.SeedSequence(
                [self.cfg.seed, self.cfg.joint_initial_rollout]
            ).spawn(2)
            self._task_rng = torch.Generator(device=self.device)
            self._task_rng.manual_seed(int(task_seed.generate_state(1, dtype=np.uint64)[0]))
            self._phase_rng = np.random.default_rng(phase_seed)
        self._sequential_cursor = 0
        n = self.num_envs
        device = self.device
        self._task_index = torch.zeros(n, dtype=torch.long, device=device)
        self._task_max_steps = torch.full((n,), 2400, dtype=torch.long, device=device)
        self._start_pos = torch.zeros((n, 2), device=device)
        self._goal_pos = torch.zeros((n, 2), device=device)
        self._goal_yaw = torch.zeros(n, device=device)
        self._obstacle_active = torch.zeros(n, dtype=torch.bool, device=device)
        self._obstacle_center = torch.zeros((n, 3), device=device)
        self._obstacle_center[:, 2] = -5.0
        self._obstacle_size = torch.tensor(BASE_OBSTACLE_SIZE, device=device).repeat(n, 1)
        if self.cfg.joint_avoidance or self.scenarios is not None:
            self._visual_obstacle_sizes = [BASE_OBSTACLE_SIZE] * n
            self.joint_terminal_observations = {}
            self.joint_terminal_depth = {}
        if self.cfg.fixed_task_index >= 0 and self.scenarios is None:
            obstacle = self._tasks[self.cfg.fixed_task_index].obstacle
            if obstacle is not None:
                for env_id in range(n):
                    self._set_obstacle_size(env_id, obstacle["size"])
                self._obstacle_size[:] = torch.tensor(obstacle["size"], device=device)
        self._cart_center = torch.zeros((n, 3), device=device)
        self._cart_size = torch.tensor((0.62, 0.42, 0.96), device=device).repeat(n, 1)
        self._cart_active = torch.zeros(n, dtype=torch.bool, device=device)
        self._cart_timeline = torch.zeros(n, dtype=torch.bool, device=device)
        self._cart_phase0 = torch.zeros(n, device=device)
        self._cart_lane_y = torch.zeros(n, device=device)
        self._previous_wheel_targets = torch.zeros((n, 2), device=device)
        self._prev_distance = torch.zeros(n, device=device)
        self._hold_steps = torch.zeros(n, dtype=torch.long, device=device)
        self._candidate = torch.zeros(n, dtype=torch.bool, device=device)
        self._success = torch.zeros(n, dtype=torch.bool, device=device)
        self._collision = torch.zeros(n, dtype=torch.bool, device=device)
        self._stopped = torch.zeros(n, dtype=torch.bool, device=device)
        self._timeout = torch.zeros(n, dtype=torch.bool, device=device)
        self._near_goal = torch.zeros(n, dtype=torch.bool, device=device)
        self._heading_error = torch.zeros(n, device=device)
        self.last_position_error = torch.zeros(n, device=device)
        self.last_heading_error = torch.zeros(n, device=device)
        self._history_dirty = torch.ones(n, dtype=torch.bool, device=device)
        self.lidar_history = TorchObservationHistory(n, self._fusion, device=device)
        self.depth_history = TorchDepthHistory(n, self._fusion, device=device)
        self.wheel_targets = torch.zeros((n, 2), device=device)
        self._episode_reward_components = {
            name: torch.zeros(n, device=device)
            for name in ("progress", "time", "smoothness", "heading", "collision", "success")
        }
        if self.scenarios is not None and self.cfg.terminal_speed_weight:
            self._episode_reward_components["terminal_speed"] = torch.zeros(n, device=device)
        if self.scenarios is not None and self.cfg.box_risk_weight:
            self._episode_reward_components["box_risk"] = torch.zeros(n, device=device)
            self._previous_box_clearance = torch.full((n,), float("inf"), device=device)
        self._episode_min_clearance = torch.full((n,), float("inf"), device=device)
        if self.scenarios is not None:
            self._active_goal = torch.zeros((n, 2), device=device)
            self._active_goal_yaw = torch.zeros(n, device=device)
            self._goal_is_final = torch.zeros(n, device=device, dtype=torch.bool)
            self._route_progress = torch.zeros(n, device=device)
            self._previous_pose_xy = torch.zeros((n, 2), device=device)
            self._previous_pose_yaw = torch.zeros(n, device=device)
            self._pose_speed = torch.zeros((n, 2), device=device)
        if self.cfg.joint_avoidance:
            group_id = {
                family: index
                for index, families in enumerate(JOINT_TRAIN_FAMILIES.values())
                for family in families
            }
            self._joint_task_groups = torch.tensor([group_id[task.family] for task in self._tasks], device=device)
            self._joint_rollout_counts = JointRolloutCounts(device)
            self._previous_clearance = torch.zeros((n, 2), device=device)
            self._previous_clearance_valid = torch.zeros((n, 2), dtype=torch.bool, device=device)
            self._pass_steps = torch.zeros((n, 2), dtype=torch.long, device=device)
            self._pass_axis = torch.zeros((n, 2), device=device)
            self._pass_thresholds = torch.zeros((n, 2), device=device)
            self._previous_projection = torch.zeros((n, 2), device=device)
            self._collision_sources = {
                source: torch.zeros(n, dtype=torch.bool, device=device)
                for source in ("contact", "cart", "obstacle", "wall")
            }
            for name in ("risk", "pass"):
                self._episode_reward_components[name] = torch.zeros(n, device=device)

    def _ensure_wheel_ids(self):
        if self._wheel_ids is None:
            self._wheel_ids, _ = self.robot.find_joints(
                ["left_wheel_joint", "right_wheel_joint"]
            )

    def _local_xy(self):
        return self.robot.data.root_pos_w[:, :2] - self.scene.env_origins[:, :2]

    def _pre_physics_step(self, actions: torch.Tensor):
        self.actions = torch.clamp(actions, -1.0, 1.0)
        if self.scenarios is None:
            self.actions[self._candidate] = 0.0
        targets = self.actions * self._action.max_wheel_rad_s
        self.wheel_targets = torch.stack(limit_wheel_action(targets[:, 0], targets[:, 1], self._action), dim=-1)

    def _apply_action(self):
        self._ensure_wheel_ids()
        self._update_cart(torch.arange(self.num_envs, device=self.device))
        self._write_cart(torch.arange(self.num_envs, device=self.device))
        self.robot.set_joint_velocity_target(self.wheel_targets, joint_ids=self._wheel_ids)

    def _update_cart(self, env_ids, time_s=None):
        if time_s is None:
            time_s = self.episode_length_buf[env_ids] * self.step_dt
        if self.scenarios is not None:
            task_ids = self._task_index[env_ids]
            self._cart_center[env_ids] = self.scenarios.cart_position(task_ids, time_s)
            self._cart_active[env_ids] = self.scenarios.cart_active[task_ids]
            return
        enter_t = 3.19 / 0.7
        exit_t = 4.01 / 0.7
        cycle = enter_t + 8.0 + exit_t + 10.0
        t = (self._cart_phase0[env_ids] * cycle + time_s) % cycle
        entering = t < enter_t
        stopped = (t >= enter_t) & (t < enter_t + 8.0)
        exiting = (t >= enter_t + 8.0) & (t < enter_t + 8.0 + exit_t)
        x = torch.full_like(t, -4.01)
        x = torch.where(entering, 3.19 - 0.7 * t, x)
        x = torch.where(stopped, torch.zeros_like(x), x)
        x = torch.where(exiting, -0.7 * (t - enter_t - 8.0), x)
        active = entering | stopped | exiting
        parked = ~self._cart_timeline[env_ids]
        x = torch.where(parked, torch.full_like(x, 3.19), x)
        active = active | parked
        self._cart_center[env_ids, 0] = x
        self._cart_center[env_ids, 1] = self._cart_lane_y[env_ids]
        self._cart_center[env_ids, 2] = 0.48
        self._cart_active[env_ids] = active

    def _write_cart(self, env_ids):
        centers = self._cart_center[env_ids].clone()
        centers[:, :2] += self.scene.env_origins[env_ids, :2]
        quat = torch.zeros((len(env_ids), 4), device=self.device)
        quat[:, 0] = 1.0
        self.cart.write_root_pose_to_sim(torch.cat([centers, quat], dim=1), env_ids=env_ids)

    def _write_obstacles(self, env_ids):
        centers = self._obstacle_center[env_ids].clone()
        inactive = ~self._obstacle_active[env_ids]
        centers[inactive, 2] = -5.0
        centers[:, :2] += self.scene.env_origins[env_ids, :2]
        quat = torch.zeros((len(env_ids), 4), device=self.device)
        quat[:, 0] = 1.0
        self.obstacle.write_root_pose_to_sim(torch.cat([centers, quat], dim=1), env_ids=env_ids)

    def _scan_distances(self, env_ids=slice(None)):
        lidar_data = self.lidar.data
        quat = lidar_data.quat_w[env_ids]
        pos = lidar_data.pos_w[env_ids]
        repeated_quat = quat.repeat(1, self.lidar.num_rays)
        starts = quat_apply(repeated_quat, self.lidar.ray_starts[env_ids]) + pos.unsqueeze(1)
        directions = quat_apply(repeated_quat, self.lidar.ray_directions[env_ids])
        static = torch.linalg.vector_norm(lidar_data.ray_hits_w[env_ids] - starts, dim=-1)
        cart_centers = self._cart_center[env_ids].clone()
        cart_centers[:, :2] += self.scene.env_origins[env_ids, :2]
        cart_distance = ray_aabb_distances(
            starts, directions, cart_centers, self._cart_size[env_ids], self._cart_active[env_ids]
        )
        obstacle_centers = self._obstacle_center[env_ids].clone()
        obstacle_centers[:, :2] += self.scene.env_origins[env_ids, :2]
        obstacle_distance = ray_aabb_distances(
            starts, directions, obstacle_centers, self._obstacle_size[env_ids], self._obstacle_active[env_ids]
        )
        scan = torch.minimum(static, torch.minimum(cart_distance, obstacle_distance))
        return torch.nan_to_num(scan, nan=12.0, posinf=12.0, neginf=12.0).clamp(0.0, 12.0)

    def _contact_collision(self):
        collision = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        for sensor in self.contact_sensors:
            forces = sensor.data.force_matrix_w
            if forces.numel() > 0:
                collision |= torch.linalg.vector_norm(forces, dim=-1).amax(dim=(1, 2)) > 0.1
        return collision

    def minimum_clearance(self):
        """Geometric robot clearance, including obstacles outside the lidar plane."""
        cart, obstacle, walls = self._clearances(self._local_xy())
        return torch.minimum(walls, torch.minimum(cart, obstacle))

    def _clearances(self, local):
        cart = box_circle_clearance(
            local,
            self._cart_center[:, :2],
            self._cart_size[:, :2],
            ROBOT_RADIUS,
            self._cart_active,
        )
        obstacle = box_circle_clearance(
            local,
            self._obstacle_center[:, :2],
            self._obstacle_size[:, :2],
            ROBOT_RADIUS,
            self._obstacle_active,
        )
        walls = torch.minimum(
            ROOM_HALF_X - WALL_T / 2 - local[:, 0].abs(),
            ROOM_HALF_Y - WALL_T / 2 - local[:, 1].abs(),
        ) - ROBOT_RADIUS
        if self.scenarios is not None:
            walls = torch.minimum(walls, self.scenarios.wall_clearance(local, ROBOT_RADIUS))
        return cart, obstacle, walls

    def _get_dones(self):
        local = self._local_xy()
        delta = self._goal_pos - local
        distance = torch.linalg.vector_norm(delta, dim=-1)
        yaw_error = torch.atan2(
            torch.sin(self._goal_yaw - self.robot.data.heading_w),
            torch.cos(self._goal_yaw - self.robot.data.heading_w),
        )
        linear = torch.linalg.vector_norm(self.robot.data.root_lin_vel_b[:, :2], dim=-1)
        angular = self.robot.data.root_ang_vel_b[:, 2].abs()
        if self.scenarios is not None:
            yaw_delta = self.robot.data.heading_w - self._previous_pose_yaw
            linear = torch.linalg.vector_norm(local - self._previous_pose_xy, dim=-1) / self.step_dt
            angular = torch.atan2(yaw_delta.sin(), yaw_delta.cos()).abs() / self.step_dt
            self._previous_pose_xy.copy_(local)
            self._previous_pose_yaw.copy_(self.robot.data.heading_w)
            self._pose_speed = torch.stack((linear, angular), dim=-1)
        candidate = (distance <= self._success_cfg.position_m) & (
            yaw_error.abs() <= math.radians(self._success_cfg.yaw_deg)
        )
        stopped = (linear <= self._success_cfg.stop_linear_mps) & (
            angular <= self._success_cfg.stop_angular_rad_s
        )
        self._stopped = stopped
        holding = candidate & stopped
        self._hold_steps = torch.where(
            holding, self._hold_steps + 1, torch.zeros_like(self._hold_steps)
        )
        self._candidate = candidate

        cart_collision = box_circle_collision(
            local, self._cart_center[:, :2], self._cart_size[:, :2], ROBOT_RADIUS, self._cart_active
        )
        obstacle_collision = box_circle_collision(
            local,
            self._obstacle_center[:, :2],
            self._obstacle_size[:, :2],
            ROBOT_RADIUS,
            self._obstacle_active,
        )
        wall_collision = (
            (local[:, 0].abs() > ROOM_HALF_X - WALL_T / 2 - ROBOT_RADIUS)
            | (local[:, 1].abs() > ROOM_HALF_Y - WALL_T / 2 - ROBOT_RADIUS)
        )
        if self.scenarios is not None:
            wall_collision |= self.scenarios.wall_clearance(local, ROBOT_RADIUS) <= 0.0
        contact_collision = self._contact_collision()
        self._collision = contact_collision | cart_collision | obstacle_collision | wall_collision
        if self.cfg.joint_avoidance:
            self._collision_sources.update(
                contact=contact_collision, cart=cart_collision, obstacle=obstacle_collision, wall=wall_collision
            )
        elif self.scenarios is not None:
            self.extras.update(collision_contact=contact_collision, collision_cart=cart_collision,
                               collision_obstacle=obstacle_collision, collision_wall=wall_collision)
        self._success = (
            candidate
            & holding
            & (self._hold_steps * self.step_dt >= self._success_cfg.hold_s - 1e-6)
            & ~self._collision
        )
        self._near_goal = distance <= self.cfg.near_goal_m
        self._heading_error = yaw_error
        self.last_position_error = distance.detach().clone()
        self.last_heading_error = yaw_error.detach().clone()
        if self.cfg.joint_avoidance or self.scenarios is not None:
            timeout = (self.episode_length_buf >= self._task_max_steps) & ~(self._collision | self._success)
        else:
            timeout = self.episode_length_buf >= self._task_max_steps - 1
        self._timeout = timeout
        return (self._collision | self._success), timeout

    def _joint_reward(self, local, clearance):
        eligible = torch.stack((self._cart_timeline, self._obstacle_active), dim=-1)
        passed = self._pass_steps > 0
        pending = eligible & ~passed & torch.isfinite(clearance)
        risk = risk_penalty(
            clearance, self._previous_clearance, pending, self._previous_clearance_valid,
            step_dt=self.step_dt,
            max_forward_mps=self._action.max_wheel_rad_s * self._action.wheel_radius_m,
        )
        nearest = torch.where(pending, clearance, float("inf")).argmin(dim=-1)
        self.extras["nearest_pending_obstacle"] = torch.where(pending.any(dim=-1), nearest, -1)
        self._previous_clearance = clearance
        self._previous_clearance_valid = pending
        box_projection = ((local - self._start_pos) * self._pass_axis).sum(dim=-1)
        projection = torch.stack((local[:, 1], box_projection), dim=-1)
        crossed = crossed_for_pass(
            self._previous_projection, projection, self._pass_thresholds, eligible, passed, self._collision
        )
        self._pass_steps = torch.where(crossed, self.episode_length_buf[:, None], self._pass_steps)
        self._previous_projection = projection
        pass_reward = crossed.sum(dim=-1) * PASS_REWARD
        for index, name in enumerate(("cart", "obstacle")):
            self.extras[f"{name}_pass_step"] = self._pass_steps[:, index].clone()
            self.extras[f"{name}_passed"] = self._pass_steps[:, index] > 0
        for name, value in self._collision_sources.items():
            self.extras[f"collision_{name}"] = value.clone()
        self.extras["step_risk"] = risk
        self.extras["step_pass"] = pass_reward
        return risk, pass_reward

    def _get_rewards(self):
        local = self._local_xy()
        distance = (torch.linalg.vector_norm(self._goal_pos - local, dim=-1) if self.scenarios is None
                    else self.scenarios.distance(self._task_index, local))
        if self.scenarios is not None:
            self._update_goal(torch.arange(self.num_envs, device=self.device), local)
        normalized_change = (
            self.wheel_targets - self._previous_wheel_targets
        ).abs().mean(dim=-1) / self._action.max_wheel_rad_s
        components = {
            "progress": 5.0 * (self._prev_distance - distance),
            "time": torch.full_like(distance, -0.02),
            "smoothness": -self.cfg.smoothness_weight * normalized_change,
            "heading": -0.1 * self._heading_error.abs() * self._near_goal,
            "collision": -10.0 * self._collision,
            "success": 20.0 * self._success * (~self._collision),
        }
        if self.scenarios is not None and self.cfg.terminal_speed_weight:
            linear, angular = self._pose_speed.unbind(dim=-1)
            components["terminal_speed"] = terminal_speed_penalty(
                self.last_position_error, self._heading_error, linear, angular, self._goal_is_final,
                weight=self.cfg.terminal_speed_weight,
            )
        cart, obstacle, walls = self._clearances(local)
        if self.scenarios is not None and self.cfg.box_risk_weight:
            active = self._obstacle_active[:, None]
            previous = self._previous_box_clearance[:, None]
            components["box_risk"] = risk_penalty(
                obstacle[:, None], previous, active, active, step_dt=self.step_dt,
                max_forward_mps=self._action.max_wheel_rad_s * self._action.wheel_radius_m,
                weight=self.cfg.box_risk_weight, range_m=self.cfg.box_risk_range_m,
            )
            self._previous_box_clearance.copy_(obstacle)
        if self.cfg.joint_avoidance:
            components["risk"], components["pass"] = self._joint_reward(
                local, torch.stack((cart, obstacle), dim=-1)
            )
        reward = sum(components.values())
        for name, value in components.items():
            self._episode_reward_components[name] += value
        self._prev_distance = distance
        self._previous_wheel_targets = self.wheel_targets.clone()
        self._ensure_wheel_ids()
        clearance = torch.minimum(walls, torch.minimum(cart, obstacle))
        self._episode_min_clearance = torch.minimum(self._episode_min_clearance, clearance)
        actual_wheels = self.robot.data.joint_vel[:, self._wheel_ids]
        linear = torch.linalg.vector_norm(self.robot.data.root_lin_vel_b[:, :2], dim=-1)
        angular = self.robot.data.root_ang_vel_b[:, 2]
        if self.scenarios is not None:
            linear, angular = self._pose_speed.unbind(dim=-1)
            self.extras["goal_is_final"] = self._goal_is_final.clone()
            self.extras["goal_xy"] = self._active_goal.clone()
            self.extras["hold_s"] = self._hold_steps * self.step_dt
        self.extras["success"] = self._success.clone()
        self.extras["collision"] = self._collision.clone()
        self.extras["timeout"] = self._timeout.clone()
        self.extras["stopped"] = self._stopped.clone()
        self.extras["position_error_m"] = self.last_position_error
        self.extras["heading_error_rad"] = self.last_heading_error
        self.extras["x_m"] = local[:, 0].clone()
        self.extras["y_m"] = local[:, 1].clone()
        self.extras["yaw_rad"] = self.robot.data.heading_w.clone()
        self.extras["clearance_m"] = clearance.clone()
        self.extras["min_clearance_m"] = self._episode_min_clearance.clone()
        exact_steps = self.cfg.joint_avoidance or self.scenarios is not None
        self.extras["steps"] = self.episode_length_buf.clone() if exact_steps else self.episode_length_buf + 1
        self.extras["task_index"] = self._task_index.clone()
        self.extras["cart_phase_seconds"] = (self._cart_phase0 * CART_CYCLE_S).clone()
        self.extras["obstacle_active"] = self._obstacle_active.clone()
        self.extras["obstacle_center_xyz"] = self._obstacle_center.clone()
        self.extras["obstacle_size_xyz"] = self._obstacle_size.clone()
        self.extras["actual_linear_mps"] = linear.clone()
        self.extras["actual_angular_rad_s"] = angular.clone()
        self.extras["target_left_wheel_rad_s"] = self.wheel_targets[:, 0].clone()
        self.extras["target_right_wheel_rad_s"] = self.wheel_targets[:, 1].clone()
        self.extras["actual_left_wheel_rad_s"] = actual_wheels[:, 0].clone()
        self.extras["actual_right_wheel_rad_s"] = actual_wheels[:, 1].clone()
        for name, value in self._episode_reward_components.items():
            self.extras[f"reward_{name}"] = value.clone()
        if self.cfg.joint_avoidance:
            self._joint_rollout_counts.record_transitions(
                self._joint_task_groups[self._task_index], self._collision | self._success | self._timeout
            )
        if exact_steps:
            self._capture_joint_terminal()
        return reward

    def pop_joint_rollout_counts(self):
        return self._joint_rollout_counts.pop()

    def _capture_joint_terminal(self):
        # DirectRLEnv calls rewards after physics and before resetting done environments.
        self.joint_terminal_observations = {}
        self.joint_terminal_depth = {}
        timeout_ids = self._timeout.nonzero(as_tuple=True)[0]
        if len(timeout_ids):
            depth = self.camera.data.output["depth"][timeout_ids]
            self.lidar_history.append(self._scan_distances(timeout_ids), timeout_ids)
            self.depth_history.append(depth, timeout_ids)
            policy = self._policy_observation(timeout_ids)
            self.joint_terminal_observations = {
                env_id: {key: value[row] for key, value in policy.items()}
                for row, env_id in enumerate(timeout_ids.tolist())
            }
        if self.cfg.capture_terminal_depth:
            ended = (self._timeout | self._success | self._collision).nonzero(as_tuple=True)[0]
            if len(ended):
                depth = self.camera.data.output["depth"][ended]
                self.joint_terminal_depth = dict(zip(ended.tolist(), depth.unbind(), strict=True))

    def _get_observations(self):
        self._ensure_wheel_ids()
        depth = self.camera.data.output["depth"]
        scan = self._scan_distances()
        dirty_ids = self._history_dirty.nonzero(as_tuple=False).squeeze(-1)
        clean_ids = (~self._history_dirty).nonzero(as_tuple=False).squeeze(-1)
        if len(dirty_ids) > 0:
            self.lidar_history.reset(scan[dirty_ids], dirty_ids)
            self.depth_history.reset(depth[dirty_ids], dirty_ids)
            self._history_dirty[dirty_ids] = False
        if len(clean_ids) > 0:
            self.lidar_history.append(scan[clean_ids], clean_ids)
            self.depth_history.append(depth[clean_ids], clean_ids)
        return {"policy": self._policy_observation()}

    def _update_goal(self, ids, xy):
        if self.cfg.goal_mode == "final":
            self._active_goal[ids] = self._goal_pos[ids]
            self._active_goal_yaw[ids] = self._goal_yaw[ids]
            self._goal_is_final[ids] = True
            return
        target, yaw, final, progress = self.scenarios.guide.select(
            self._task_index[ids], xy, self._route_progress[ids], self._goal_is_final[ids],
        )
        self._active_goal[ids] = target
        self._active_goal_yaw[ids] = yaw
        self._goal_is_final[ids] = final
        self._route_progress[ids] = progress

    def _policy_observation(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        goal_xy, goal_yaw, goal_is_final = self._goal_pos[ids], self._goal_yaw[ids], None
        if self.scenarios is not None:
            goal_xy = self._active_goal[ids]
            goal_yaw = self._active_goal_yaw[ids]
            goal_is_final = self._goal_is_final[ids]
        state = encode_state(
            goal_xy,
            self.robot.data.root_pos_w[ids, :2] - self.scene.env_origins[ids, :2],
            self.robot.data.heading_w[ids],
            goal_yaw,
            self.robot.data.joint_vel[ids][:, self._wheel_ids],
            self._previous_wheel_targets[ids],
            self._action,
            self._fusion,
            goal_is_final=goal_is_final,
            continuous_final_bearing=self.cfg.continuous_final_bearing,
        )
        return {
            "depth_history": self.depth_history.observation(env_ids),
            "lidar_history": self.lidar_history.normalized(env_ids),
            "state": state,
        }

    def _set_obstacle_size(self, env_id: int, size):
        import omni.usd
        from pxr import Gf, UsdGeom

        prim = self.obstacle.cfg.prim_path.replace("env_.*", f"env_{env_id}")
        prim = f"{prim}/geometry/mesh"
        xform = UsdGeom.Xformable(omni.usd.get_context().get_stage().GetPrimAtPath(prim))
        scale = Gf.Vec3f(*(float(size[i]) / BASE_OBSTACLE_SIZE[i] for i in range(3)))
        operation = next(
            (op for op in xform.GetOrderedXformOps() if op.GetOpType() == UsdGeom.XformOp.TypeScale),
            None,
        )
        if operation is None:
            operation = xform.AddScaleOp()
        operation.Set(scale)
        if self.cfg.joint_avoidance or self.scenarios is not None:
            self._visual_obstacle_sizes[env_id] = tuple(size)

    def _reset_idx(self, env_ids):
        super()._reset_idx(env_ids)
        env_ids = torch.as_tensor(env_ids, dtype=torch.long, device=self.device).reshape(-1)
        n = len(env_ids)
        if n == 0:
            return
        if self.scenarios is not None:
            task_indices = self.scenarios.choose(env_ids, fixed=self.cfg.fixed_task_index)
        elif self.cfg.fixed_task_index >= 0:
            task_indices = torch.full(
                (n,), self.cfg.fixed_task_index, dtype=torch.long, device=self.device
            )
        elif self.cfg.sequential_tasks:
            indices = sequential_task_indices(
                self._sequential_cursor, n, len(self._tasks)
            )
            self._sequential_cursor = (self._sequential_cursor + n) % len(self._tasks)
            task_indices = torch.tensor(indices, dtype=torch.long, device=self.device)
        else:
            task_indices = torch.multinomial(
                self._task_weights, n, replacement=True, generator=self._task_rng
            )
        self._task_index[env_ids] = task_indices
        if self.cfg.joint_avoidance:
            self._joint_rollout_counts.record_starts(self._joint_task_groups[task_indices])
        if self.scenarios is None:
            selected = [localize_task(self._tasks[index], self._phase_rng) for index in task_indices.tolist()]
        else:
            selected = [self._tasks[index] for index in task_indices.tolist()]
        self._start_pos[env_ids] = torch.tensor(
            [task["start_xy"] for task in selected], device=self.device
        )
        self._goal_pos[env_ids] = torch.tensor(
            [task["goal_xy"] for task in selected], device=self.device
        )
        self._goal_yaw[env_ids] = torch.tensor(
            [math.radians(task["goal_yaw_deg"]) for task in selected], device=self.device
        )
        self._task_max_steps[env_ids] = torch.tensor(
            [task["max_steps"] for task in selected], device=self.device
        )
        if self.scenarios is None:
            self._cart_timeline[env_ids] = torch.tensor(
                [task["cart_mode"] == "timeline" for task in selected], device=self.device
            )
            self._cart_phase0[env_ids] = torch.tensor(
                [task["phase"] for task in selected], device=self.device
            )
            self._cart_lane_y[env_ids] = torch.tensor(
                [task["cart_lane_y"] for task in selected], device=self.device
            )
        self._obstacle_active[env_ids] = torch.tensor(
            [task["obstacle"] is not None for task in selected], device=self.device
        )
        for env_id, task in zip(env_ids.tolist(), selected, strict=True):
            obstacle = task["obstacle"]
            if obstacle is None:
                self._obstacle_center[env_id] = torch.tensor((0.0, 0.0, -5.0), device=self.device)
                self._obstacle_size[env_id] = torch.tensor(BASE_OBSTACLE_SIZE, device=self.device)
            else:
                self._obstacle_center[env_id] = torch.tensor(obstacle["center"], device=self.device)
                size = torch.tensor(obstacle["size"], device=self.device)
                if self.cfg.joint_avoidance or self.scenarios is not None:
                    needs_resize = self._visual_obstacle_sizes[env_id] != tuple(obstacle["size"])
                else:
                    needs_resize = not torch.allclose(self._obstacle_size[env_id], size)
                if needs_resize:
                    self._set_obstacle_size(env_id, obstacle["size"])
                self._obstacle_size[env_id] = size

        yaw = torch.tensor(
            [math.radians(task["start_yaw_deg"]) for task in selected], device=self.device
        )
        pose = self.scene.env_origins[env_ids].clone()
        pose[:, :2] += self._start_pos[env_ids]
        pose[:, 2] = 0.04
        quat = torch.zeros((n, 4), device=self.device)
        quat[:, 0] = torch.cos(yaw / 2)
        quat[:, 3] = torch.sin(yaw / 2)
        self.robot.write_root_pose_to_sim(torch.cat([pose, quat], dim=1), env_ids=env_ids)
        self.robot.write_root_velocity_to_sim(torch.zeros((n, 6), device=self.device), env_ids=env_ids)
        self.robot.write_joint_state_to_sim(
            self.robot.data.default_joint_pos[env_ids].clone(),
            torch.zeros((n, self.robot.num_joints), device=self.device),
            env_ids=env_ids,
        )
        self._ensure_wheel_ids()
        self.robot.set_joint_velocity_target(
            torch.zeros((n, 2), device=self.device), joint_ids=self._wheel_ids, env_ids=env_ids
        )
        self._update_cart(env_ids, time_s=torch.zeros(n, device=self.device))
        self._write_cart(env_ids)
        self._write_obstacles(env_ids)
        self._prev_distance[env_ids] = torch.linalg.vector_norm(
            self._goal_pos[env_ids] - self._start_pos[env_ids], dim=-1
        )
        if self.scenarios is not None:
            self._prev_distance[env_ids] = self.scenarios.distance(task_indices, self._start_pos[env_ids])
            if self.cfg.box_risk_weight:
                self._previous_box_clearance[env_ids] = box_circle_clearance(
                    self._start_pos[env_ids], self._obstacle_center[env_ids, :2], self._obstacle_size[env_ids, :2],
                    ROBOT_RADIUS, self._obstacle_active[env_ids],
                )
            self._route_progress[env_ids] = 0.0
            self._goal_is_final[env_ids] = False
            self._previous_pose_xy[env_ids] = self._start_pos[env_ids]
            self._previous_pose_yaw[env_ids] = yaw
            self._pose_speed[env_ids] = 0.0
            self._update_goal(env_ids, self._start_pos[env_ids])
        self._previous_wheel_targets[env_ids] = 0.0
        self.wheel_targets[env_ids] = 0.0
        self._hold_steps[env_ids] = 0
        self._candidate[env_ids] = False
        self._stopped[env_ids] = False
        self._timeout[env_ids] = False
        if self.cfg.joint_avoidance:
            axis, far_edge = box_pass_projection(
                self._start_pos[env_ids], self._goal_pos[env_ids],
                self._obstacle_center[env_ids, :2], self._obstacle_size[env_ids, :2],
            )
            self._pass_axis[env_ids] = axis
            self._pass_thresholds[env_ids, 0] = (
                self._cart_lane_y[env_ids] + self._cart_size[env_ids, 1] / 2 + ROBOT_RADIUS + PASS_MARGIN_M
            )
            self._pass_thresholds[env_ids, 1] = far_edge + ROBOT_RADIUS + PASS_MARGIN_M
            self._previous_projection[env_ids, 0] = self._start_pos[env_ids, 1]
            self._previous_projection[env_ids, 1] = 0.0
            self._previous_clearance[env_ids] = 0.0
            self._previous_clearance_valid[env_ids] = False
            self._pass_steps[env_ids] = 0
            self._collision[env_ids] = False
            self._success[env_ids] = False
            for value in self._collision_sources.values():
                value[env_ids] = False
        for value in self._episode_reward_components.values():
            value[env_ids] = 0.0
        self._episode_min_clearance[env_ids] = float("inf")
        self._history_dirty[env_ids] = True
