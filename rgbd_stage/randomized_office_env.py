"""Run recorded randomized episodes against the actual Office USD physics."""

from __future__ import annotations

import math
import time
from types import SimpleNamespace

from omni.isaac.dynamic_control import _dynamic_control
from pxr import Gf, Usd, UsdGeom, UsdPhysics
import torch

from office_nav.fusion.lab_scenarios import cart_xy_at
from office_nav.fusion.office_scenarios import TriggeredOfficeCart, crosses_gate, gate_fraction
from office_nav.fusion.policy_io import FusionPolicyInput
from office_nav.fusion.route_guidance import RouteGuide
from rgbd_stage.full_office_env import FullOfficeEnv
from rgbd_stage.office_runtime import BOX_PATH


class RandomizedOfficeEnv(FullOfficeEnv):
    def __init__(
        self, simulation_app, tasks, observation_space, action_space, *,
        goal_mode, continuous_final_bearing: bool = False,
    ):
        if goal_mode not in {"guided", "final"}:
            raise ValueError("Expected guided or final Office goals")
        self.goal_mode = goal_mode
        self.continuous_final_bearing = continuous_final_bearing
        self.scenario_by_id = {task["id"]: task for task in tasks}
        self.guide = RouteGuide(
            [task["reference_xy"] for task in tasks],
            [math.radians(task["goal_yaw_deg"]) for task in tasks], device="cpu",
        )
        self.guide_ids = {task["id"]: torch.tensor([index]) for index, task in enumerate(tasks)}
        self.cart_positions = None
        self.cart_times = None
        self.triggered_cart = None
        self.motion_origin_s = None
        self.cart_target_xy = None
        base_tasks = [SimpleNamespace(**task, cart_mode="park_east") for task in tasks]
        super().__init__(
            simulation_app, base_tasks, observation_space, action_space, policy_sensors=True,
        )
        with Usd.EditContext(self.stage, self.stage.GetSessionLayer()):
            for path in ("/World/StaticObstacles/box_gap2", "/World/StaticObstacles/bin_gap3", "/World/Markers"):
                prim = self.stage.GetPrimAtPath(path)
                if prim.IsValid():
                    prim.SetActive(False)

    def _install_cart(self, motion):
        self.cart_positions = self.cart_times = self.cart_target_xy = None
        self.triggered_cart = None
        self.motion_origin_s = None
        self.cart_prim = self.stage.GetPrimAtPath(self.cfg["cart"]["prim"])
        if not self.cart_prim.IsValid():
            raise RuntimeError("Missing Office cart prim")
        with Usd.EditContext(self.stage, self.stage.GetSessionLayer()):
            self.cart_prim.SetActive(motion is not None)
            if motion is None:
                return
            rigid = UsdPhysics.RigidBodyAPI(self.cart_prim)
            if not rigid.GetKinematicEnabledAttr().Get():
                raise RuntimeError("Office cart must be kinematic")
            xform = UsdGeom.Xformable(self.cart_prim)
            ops = xform.GetOrderedXformOps()
            next_ops = {str(op.GetOpName()): op for op in ops}
            self.cart_translate = next(op for op in ops if op.GetOpType() == UsdGeom.XformOp.TypeTranslate)
            rotation = next_ops.get("xformOp:rotateZ:task")
            if rotation is None:
                rotation = xform.AddRotateZOp(opSuffix="task")
            rotation.Set(motion["yaw_deg"])
        self.cart_positions = torch.tensor([[motion[key] for key in ("park_xy", "block_xy", "exit_xy")]])
        if "enter_gate" in motion:
            self.triggered_cart = TriggeredOfficeCart(motion)
        else:
            self.cart_times = torch.tensor([[motion[key] for key in ("enter_s", "block_s", "leave_s", "clear_s")]])
        self._move_cart(0.0)

    def _move_cart(self, elapsed):
        xy = (
            self.triggered_cart.position(elapsed) if self.triggered_cart is not None
            else cart_xy_at(self.cart_positions, self.cart_times, torch.tensor([elapsed]))[0].tolist()
        )
        if xy != self.cart_target_xy:
            with Usd.EditContext(self.stage, self.stage.GetSessionLayer()):
                self.cart_translate.Set(Gf.Vec3d(*xy, 0.0))
            self.cart_target_xy = xy

    def _advance(self, target_s):
        if self.cart_positions is None or self.motion_origin_s is None:
            return super()._advance(target_s)
        deadline = time.monotonic() + 30.0
        while self.feedback.time_s + 1e-6 < target_s:
            self._move_cart(self.feedback.time_s - self.motion_origin_s)
            self.simulation_app.update()
            if time.monotonic() >= deadline:
                raise TimeoutError("Office physics clock stopped during cart motion")

    def _cart_feedback(self):
        if self.cart_positions is None:
            return None
        dc = self.drive.dc
        body = dc.get_rigid_body(str(self.cart_prim.GetPath()))
        if body == _dynamic_control.INVALID_HANDLE:
            raise RuntimeError("Office cart has no live PhysX body")
        pose = dc.get_rigid_body_pose(body).p
        xy = [float(pose.x), float(pose.y)]
        if math.dist(xy, self.cart_target_xy) > 0.06:
            raise RuntimeError(f"Office cart physics {xy} differs from command {self.cart_target_xy}")
        cart = {"xy": xy, "command_xy": self.cart_target_xy}
        if self.triggered_cart is not None:
            schedule = self.triggered_cart
            elapsed = self.feedback.time_s - self.motion_origin_s
            cart.update(
                phase=schedule.phase(elapsed), enter_s=schedule.enter_s,
                withdraw_s=schedule.withdraw_s, clear_s=schedule.clear_s,
            )
        return cart

    def reset(self, *, seed=None, options=None):
        task_id = (options or {}).get("task_id")
        if task_id not in self.scenario_by_id:
            raise ValueError("Office replay requires a task_id from the registered suite")
        spec = self.scenario_by_id[task_id]
        self.progress = torch.zeros(1)
        self.final = torch.full((1,), self.goal_mode == "final", dtype=torch.bool)
        self.passes = {}
        self.observed_box_side = None
        self._install_cart(spec["cart"])
        obs, info = super().reset(seed=seed, options=options)
        if (options or {}).get("hide_box"):
            if spec["obstacle"] is None:
                raise ValueError("The render-only occlusion requires a physical box")
            with Usd.EditContext(self.stage, self.stage.GetSessionLayer()):
                UsdGeom.Imageable(self.stage.GetPrimAtPath(BOX_PATH)).MakeInvisible()
            # Warm the histories with the same preprocessed observation source after the visibility edit.
            self._advance(self.feedback.time_s + 0.10)
            self.inputs = FusionPolicyInput()
            self.previous = self._measure()
            self.start_s = self.last_s = self.feedback.time_s
            obs = self._observation(self.previous)
        self.motion_origin_s = self.start_s
        if self.triggered_cart is not None:
            self.triggered_cart.observe(0., self.previous["xy"])
        self._cart_feedback()
        return obs, info

    def _observation(self, sample):
        goal_xy, yaw = self.task.goal_xy, self.goal_yaw
        if self.goal_mode == "guided":
            goal, heading, self.final, self.progress = self.guide.select(
                self.guide_ids[self.task.id], torch.tensor([sample["xy"]]), self.progress, self.final,
            )
            goal_xy, yaw = goal[0].tolist(), float(heading[0])
        self.target_info = {"xy": goal_xy, "yaw_rad": yaw, "final": bool(self.final[0])}
        raw = self.reader.read_policy_sync()
        batched = self.inputs.observe(
            raw["depth"], raw["lidar"][:, :2], robot_xy=sample["xy"], robot_yaw_rad=sample["yaw_rad"],
            goal_xy=goal_xy, goal_yaw_rad=yaw, goal_is_final=bool(self.final[0]),
            continuous_final_bearing=self.continuous_final_bearing,
            measured_wheel_rad_s=sample["wheel_rad_s"], previous_wheel_rad_s=self.drive.commanded,
        )
        return {key: value[0].copy() for key, value in batched.items()}

    def step(self, action):
        previous = self.previous["xy"]
        previous_s = self.last_s - self.start_s
        obs, reward, terminated, truncated, info = super().step(action)
        if self.triggered_cart is not None:
            self.triggered_cart.observe(info["simulation_s"], info["xy"])
        if not info["collision"]:
            for name, gate in self.task.gates.items():
                fraction = gate_fraction(previous, info["xy"], gate)
                if name in self.passes or fraction is None:
                    continue
                time_s = info["simulation_s"]
                if self.triggered_cart is not None:
                    time_s = previous_s + fraction * (time_s - previous_s)
                    if name == "cart" and self.triggered_cart.phase(time_s) != "cleared":
                        continue
                    if name == "box" and "cart" not in self.passes:
                        continue
                self.passes[name] = time_s
            if self.observed_box_side is None and "box" in self.task.gates:
                gate = self.task.gates["box"]
                axis = gate["axis"]
                box = self.task.obstacle["center"]
                if crosses_gate(previous, info["xy"], {**gate, "plane": box[axis]}):
                    fraction = (box[axis] - previous[axis]) / (info["xy"][axis] - previous[axis])
                    lateral = 1 - axis
                    crossing = previous[lateral] + fraction * (info["xy"][lateral] - previous[lateral])
                    signed = (crossing - box[lateral]) * gate["direction"] * (1 if axis == 0 else -1)
                    self.observed_box_side = "left" if signed > 0 else "right"
        info["pose_success"] = info["success"]
        info["success"] = info["success"] and len(self.passes) == len(self.task.gates)
        info["gate_pass_s"] = dict(self.passes)
        info["box_side"] = self.observed_box_side
        info["target"] = self.target_info
        info["cart"] = self._cart_feedback()
        return obs, reward, terminated, truncated, info
