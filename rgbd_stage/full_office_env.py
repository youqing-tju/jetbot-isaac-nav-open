"""Single-environment PPO adapter for the full Office Isaac Sim scene."""

from __future__ import annotations

import asyncio
import math
import time

import gymnasium as gym
import numpy as np
import omni.timeline
import omni.usd
from omni.isaac.dynamic_control import _dynamic_control
from pxr import PhysxSchema, Usd, UsdPhysics

from office_nav.fusion.contract import evaluate_success
from office_nav.fusion.policy_io import FusionPolicyInput, wheel_targets_from_action
from office_nav.fusion.rewards import RewardWeights, approach_penalty, step_reward
from rgbd_stage.observation_io import RgbdObservationIO
from rgbd_stage.office_arrival import measure_arrival
from rgbd_stage.office_runtime import (
    ACTION, SUCCESS, PhysicsFeedback, WheelDrive, box_clearance, prepare_stage, set_static_box,
)
from rgbd_stage.scene_config import load_config


class FullOfficeEnv(gym.Env):
    """Step the same RGB-D Office and wheel interface used for deployment."""

    def __init__(
        self, simulation_app, tasks, observation_space, action_space,
        weights=RewardWeights(), *, lab_timing=False, policy_sensors=False,
    ):
        super().__init__()
        self.simulation_app = simulation_app
        self.tasks = tuple(tasks)
        if not self.tasks or any(task.cart_mode != "park_east" for task in self.tasks):
            raise ValueError("Full Office fine-tuning requires static tasks")
        self.observation_space = observation_space
        self.action_space = action_space
        self.weights = weights
        self.policy_sensors = policy_sensors or lab_timing
        self.dt = 1.0 / ACTION.control_hz
        self.cfg = load_config()
        if self.policy_sensors:
            self.cfg["camera"].update(width=160, height=120)
        self.drive = None
        self.timeline = omni.timeline.get_timeline_interface()
        context = omni.usd.get_context()
        print(f"OFFICE_OPEN {self.cfg['scene']}", flush=True)
        if not context.open_stage(self.cfg["scene"]):
            raise RuntimeError(f"Unable to open full Office at {self.cfg['scene']}")
        self.stage = context.get_stage()
        self.simulation_app.update()
        if lab_timing:
            self._configure_lab_timing()
        disabled = prepare_stage(self.stage, self.cfg, self.tasks[0])
        print(f"OFFICE_WHEEL_GRAPHS_DISABLED {disabled}", flush=True)
        self.feedback = PhysicsFeedback(self.cfg["robot"]["prim"])
        self.reader = RgbdObservationIO(self.stage, self.cfg)
        future = asyncio.ensure_future(self.reader.init(include_rgb=not self.policy_sensors))
        deadline = time.monotonic() + 75.0
        while not future.done():
            self.simulation_app.update()
            if time.monotonic() >= deadline:
                future.cancel()
                raise TimeoutError("Office render products did not initialize")
        future.result()
        self.timeline.set_play_every_frame(True)
        self.timeline.play()
        self._advance(0.20)
        self.drive = WheelDrive(self.cfg["robot"]["prim"])
        self.drive.command((0.0, 0.0))
        self.needs_reset = True

    def _configure_lab_timing(self):
        from omni.kit.viewport.utility import get_active_viewport

        physics_scene = next(prim for prim in self.stage.Traverse() if prim.IsA(UsdPhysics.Scene))
        with Usd.EditContext(self.stage, self.stage.GetSessionLayer()):
            self.stage.SetTimeCodesPerSecond(30)
            self.stage.SetFramesPerSecond(30)
            PhysxSchema.PhysxSceneAPI.Apply(physics_scene).CreateTimeStepsPerSecondAttr().Set(30)
        self.timeline.set_target_framerate(30)
        viewport = get_active_viewport()
        if viewport is not None:
            viewport.updates_enabled = False
        print("OFFICE_LAB_TIMING physics_hz=30 control_hz=10 depth=160x120", flush=True)

    def _advance(self, target_s):
        deadline = time.monotonic() + 30.0
        while self.feedback.time_s + 1e-6 < target_s:
            self.simulation_app.update()
            if time.monotonic() >= deadline:
                raise TimeoutError("Office physics clock stopped")

    def _observation(self, sample):
        raw = self.reader.read_policy_sync() if self.policy_sensors else self.reader.read_sync()
        batched = self.inputs.observe(
            raw["depth"], raw["lidar"][:, :2],
            robot_xy=sample["xy"], robot_yaw_rad=sample["yaw_rad"],
            goal_xy=self.task.goal_xy, goal_yaw_rad=self.goal_yaw,
            measured_wheel_rad_s=sample["wheel_rad_s"], previous_wheel_rad_s=self.drive.commanded,
        )
        return {name: array[0].copy() for name, array in batched.items()}

    def _measure(self, previous=None, elapsed_s=0.0):
        sample = self.drive.read()
        if not self.timeline.is_playing() or sample["z"] < -0.25:
            raise RuntimeError(f"Invalid robot physics in {self.task.id}")
        if not np.allclose(sample["wheel_target_rad_s"], self.drive.commanded, atol=1e-5, rtol=0):
            raise RuntimeError(f"Office wheel readback {sample['wheel_target_rad_s']} != {self.drive.commanded}")
        measure_arrival(sample, previous, elapsed_s, self.task.goal_xy, self.goal_yaw, SUCCESS)
        sample["box_clearance_m"] = (
            box_clearance(sample["xy"], self.task.obstacle, self.cfg["robot"]["radius_m"])
            if self.task.obstacle else None
        )
        return sample

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        task_id = (options or {}).get("task_id")
        if task_id is None:
            self.task = self.tasks[int(self.np_random.integers(len(self.tasks)))]
        else:
            self.task = next(task for task in self.tasks if task.id == task_id)
        self.goal_yaw = math.radians(self.task.goal_yaw_deg)
        self.inputs = FusionPolicyInput()
        with Usd.EditContext(self.stage, self.stage.GetSessionLayer()):
            set_static_box(self.stage, self.task.obstacle)
        self._reset_robot()
        self.feedback.contacts.clear()
        self._advance(self.feedback.time_s + 0.65)
        sample = self._measure()
        if self.feedback.contacts or math.dist(sample["xy"], self.task.start_xy) > 0.05:
            raise RuntimeError(
                f"Invalid reset {self.task.id}: xy={sample['xy']}, contacts={sorted(self.feedback.contacts)}"
            )
        self.start_s = self.last_s = self.feedback.time_s
        self.ticks = 0
        self.previous = sample
        self.needs_reset = False
        return self._observation(sample), {"task_id": self.task.id}

    def _reset_robot(self):
        drive = self.drive
        drive.command((0.0, 0.0))
        pose = _dynamic_control.Transform()
        yaw = math.radians(self.task.start_yaw_deg)
        pose.p = (*self.task.start_xy, float(self.cfg["robot"]["physics_root_z"]))
        pose.r = (0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2))
        drive.dc.set_rigid_body_pose(drive.body, pose)
        drive.dc.set_rigid_body_linear_velocity(drive.body, (0.0, 0.0, 0.0))
        drive.dc.set_rigid_body_angular_velocity(drive.body, (0.0, 0.0, 0.0))
        states = drive.dc.get_articulation_dof_states(drive.art, _dynamic_control.STATE_VEL)
        states["vel"] = 0.0
        drive.dc.set_articulation_dof_states(drive.art, states, _dynamic_control.STATE_VEL)

    def step(self, action):
        if self.needs_reset:
            raise RuntimeError("Reset the Office episode before stepping")
        previous_action = self.drive.commanded
        actual = wheel_targets_from_action(action, ACTION)
        self.drive.command(actual)
        self.ticks += 1
        self._advance(self.start_s + self.ticks * self.dt)
        now = self.feedback.time_s
        elapsed = now - self.last_s
        if not 0.5 * self.dt <= elapsed <= 1.5 * self.dt:
            raise RuntimeError(f"Office {self.task.id} step {self.ticks} advanced {elapsed:.4f} s")
        sample = self._measure(self.previous, elapsed)
        collision = bool(self.feedback.contacts)
        success = not collision and evaluate_success(sample, SUCCESS)
        terminated = collision or success
        truncated = self.ticks >= self.task.max_steps and not terminated

        reward = step_reward(
            previous_action, actual, self.previous["position_error_m"], sample["position_error_m"],
            collision, success, sample["position_error_m"] <= 0.12,
            math.radians(sample["yaw_error_deg"]), weights=self.weights,
        )
        if self.task.obstacle:
            reward += approach_penalty(
                self.previous["box_clearance_m"], sample["box_clearance_m"], weights=self.weights,
            )
        observation = self._observation(sample)
        self.previous, self.last_s = sample, now
        self.needs_reset = terminated or truncated
        info = dict(
            sample, task_id=self.task.id, step=self.ticks, simulation_s=now - self.start_s,
            success=success, collision=collision, contacts=sorted(self.feedback.contacts),
            timed_out=truncated, commanded_wheel_rad_s=actual,
            ground_contact_seen=self.feedback.ground_contact_seen,
        )
        if self.needs_reset:
            self.drive.command((0.0, 0.0))
            info["terminal_wheel_targets_rad_s"] = self.drive.read()["wheel_target_rad_s"]
        return observation, reward, terminated, truncated, info

    def close(self):
        if self.drive is not None:
            self.drive.command((0.0, 0.0))
            self.drive = None
        self.timeline.pause()
