"""JetBot navigation Gymnasium environment (direct training in headless Isaac Sim, without ROS2).

Caller must create SimulationApp before importing this module
(see ordering in train.py / evaluate.py).
"""

import sys
from pathlib import Path

import gymnasium as gym
import numpy as np
from gymnasium import spaces

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "isaacsim_ext"))

from rewards import RewardConfig, build_observation, relative_goal  # noqa: E402

from jetbot import (  # noqa: E402
    LIDAR_MAX_RANGE,
    MAX_ANGULAR_VEL,
    MAX_LINEAR_VEL,
    add_lidar,
    apply_cmd_vel,
    get_base_state,
    read_lidar,
    spawn_jetbot,
)
from scenes import build_scene, update_dynamic_obstacles  # noqa: E402

N_BINS = 64
OBS_DIM = N_BINS + 5
COLLISION_DIST = 0.16   # Minimum scan distance below this threshold is a collision (JetBot radius ~0.11 + margin)
GOAL_TOL = 0.25


def _yaw_from_quat(quat_wxyz) -> float:
    w, x, y, z = quat_wxyz
    return float(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


class JetBotNavEnv(gym.Env):
    """Observation: 64 LiDAR bins + goal (distance, sin, cos) + (v, w); action: continuous (v, w)."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        world,
        scene_name: str = "room",
        reward_cfg: RewardConfig = None,
        max_steps: int = 500,
        control_decimation: int = 6,   # 60 Hz physics / 6 = 10 Hz control
        sensor_noise_std: float = 0.01,
        domain_randomization: bool = True,
        gpu_physics: bool = False,
        render: bool = False,
    ):
        super().__init__()
        self.world = world
        self.reward_cfg = reward_cfg or RewardConfig()
        self.max_steps = max_steps
        self.control_decimation = control_decimation
        self.sensor_noise_std = sensor_noise_std
        self.domain_randomization = domain_randomization
        self._render = render

        if gpu_physics:
            # PhysX GPU pipeline: offload rigid body/joint solving to GPU, leave CPU for sampling
            import omni.usd
            from pxr import PhysxSchema

            scene_prim = omni.usd.get_context().get_stage().GetPrimAtPath("/physicsScene")
            api = PhysxSchema.PhysxSceneAPI.Apply(scene_prim)
            api.CreateEnableGPUDynamicsAttr().Set(True)
            api.CreateBroadphaseTypeAttr().Set("GPU")

        self.scene_spec = build_scene(world, scene_name)
        self.handles = spawn_jetbot(world, position=(*self.scene_spec.start_xy, 0.0))
        add_lidar(self.handles)
        world.reset()

        self.observation_space = spaces.Box(0.0, 1.0, shape=(OBS_DIM,), dtype=np.float32)
        # Velocity/goal bearing dimensions may be negative
        self.observation_space.low[-5:] = -1.0
        self.action_space = spaces.Box(
            low=np.array([-MAX_LINEAR_VEL, -MAX_ANGULAR_VEL], dtype=np.float32),
            high=np.array([MAX_LINEAR_VEL, MAX_ANGULAR_VEL], dtype=np.float32),
        )

        self._rng = np.random.default_rng(0)
        self._t = 0.0
        self._steps = 0
        self._prev_dist = 0.0
        self._prev_omega = 0.0
        self._goal = np.array(self.scene_spec.goal_xy)
        self._episode_stats = None

    # ---------------- Gym API ----------------

    def reset(self, seed=None, options=None):
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        xmin, xmax, ymin, ymax = self.scene_spec.bounds

        if self.domain_randomization:
            start = self._rng.uniform([xmin, ymin], [xmax, ymax])
            while True:  # Goal at least 1.5 m from start
                goal = self._rng.uniform([xmin, ymin], [xmax, ymax])
                if np.linalg.norm(goal - start) > 1.5:
                    break
            self._scatter_obstacles(exclude=[start, goal])
        else:
            start = np.array(self.scene_spec.start_xy)
            goal = np.array(self.scene_spec.goal_xy)

        self._goal = goal
        yaw = float(self._rng.uniform(-np.pi, np.pi))
        self.handles.robot.set_world_pose(
            position=np.array([start[0], start[1], 0.0]),
            orientation=np.array([np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)]),
        )
        self.handles.robot.set_linear_velocity(np.zeros(3))
        self.handles.robot.set_angular_velocity(np.zeros(3))
        self.world.reset()

        self._steps = 0
        self._prev_omega = 0.0
        self._prev_dist = relative_goal(start, yaw, goal)[0]
        self._episode_stats = {
            "path": [start.copy()],
            "jerks": [],
            "min_clearance": LIDAR_MAX_RANGE,
        }
        return self._obs(), {}

    def step(self, action):
        v, w = float(action[0]), float(action[1])
        for _ in range(self.control_decimation):
            apply_cmd_vel(self.handles, v, w)
            self.world.step(render=self._render)
            self._t += self.world.get_physics_dt()
            update_dynamic_obstacles(self.scene_spec, self._t)

        pos, quat, lin, ang = get_base_state(self.handles)
        yaw = _yaw_from_quat(quat)
        scan = read_lidar(self.handles)
        if self.sensor_noise_std > 0:
            scan = np.clip(
                scan + self._rng.normal(0, self.sensor_noise_std, scan.shape),
                0.0, LIDAR_MAX_RANGE,
            )

        dist, _ = relative_goal(pos[:2], yaw, self._goal)
        min_scan = float(scan.min())
        collided = min_scan < COLLISION_DIST
        reached = dist < GOAL_TOL
        reward, components = self._reward(dist, collided, reached, w, min_scan)

        self._steps += 1
        self._episode_stats["path"].append(pos[:2].copy())
        self._episode_stats["jerks"].append(abs(w - self._prev_omega))
        self._episode_stats["min_clearance"] = min(self._episode_stats["min_clearance"], min_scan)
        self._prev_dist = dist
        self._prev_omega = w

        terminated = bool(reached or collided)
        truncated = self._steps >= self.max_steps
        info = {"reward_components": components, "dist": dist, "collided": collided}
        if terminated or truncated:
            info["episode_stats"] = self._final_stats(reached, collided)
        obs = self._obs(scan=scan, v=float(lin[0]), w=float(ang[2]))
        return obs, reward, terminated, truncated, info

    # ---------------- Internals ----------------

    def _reward(self, dist, collided, reached, w, min_scan):
        from rewards import compute_step_reward

        return compute_step_reward(
            prev_dist=self._prev_dist,
            dist=dist,
            collided=collided,
            reached=reached,
            angular_vel=w,
            prev_angular_vel=self._prev_omega,
            min_scan=min_scan,
            cfg=self.reward_cfg,
        )

    def _obs(self, scan=None, v=0.0, w=0.0):
        pos, quat, _, _ = get_base_state(self.handles)
        yaw = _yaw_from_quat(quat)
        if scan is None:
            scan = read_lidar(self.handles)
        return build_observation(scan, pos[:2], yaw, self._goal, v, w)

    def _scatter_obstacles(self, exclude, keep_clear=0.8):
        """Randomly reposition static obstacles, avoiding spawns and goals."""
        xmin, xmax, ymin, ymax = self.scene_spec.bounds
        i = 0
        while True:
            name = f"obs_{i}"
            try:
                cuboid = self.world.scene.get_object(name)
            except Exception:
                break
            if cuboid is None:
                break
            for _ in range(50):
                p = self._rng.uniform([xmin, ymin], [xmax, ymax])
                if all(np.linalg.norm(p - e) > keep_clear for e in exclude):
                    _, quat = cuboid.get_world_pose()
                    z = cuboid.get_world_pose()[0][2]
                    cuboid.set_world_pose(position=np.array([p[0], p[1], z]), orientation=quat)
                    break
            i += 1

    def _final_stats(self, reached, collided):
        path = self._episode_stats["path"]
        length = float(sum(np.linalg.norm(path[i + 1] - path[i]) for i in range(len(path) - 1)))
        return {
            "success": bool(reached),
            "collided": bool(collided),
            "path_length": length,
            "duration": self._steps * self.control_decimation * self.world.get_physics_dt(),
            "shortest_path": float(np.linalg.norm(path[-1] - path[0])),
            "min_clearance": float(self._episode_stats["min_clearance"]),
            "angular_jerks": list(self._episode_stats["jerks"]),
        }
