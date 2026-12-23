"""Nav2 and hybrid control runtime for the frozen RGB-D Office scene."""

from __future__ import annotations

import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np

from office_nav.evaluation.office_abc import load_abc_tasks
from office_nav.fusion.contract import ActionContract, SuccessConfig, evaluate_success
from office_nav.fusion.office_scenarios import crosses_gate, gate_fraction
from rgbd_stage.office_arrival import measure_arrival

ACTION = ActionContract()
SUCCESS = SuccessConfig()


def twist_to_wheels(linear, angular, *, radius, track):
    left = (linear - angular * track / 2.0) / radius
    right = (linear + angular * track / 2.0) / radius
    return left, right


def classify_terminal(*, collision, strict_success, nav2_status, timed_out):
    if collision:
        return "collision"
    if strict_success:
        return "success"
    if timed_out:
        return "timeout"
    if nav2_status == 4:
        return "nav2_only"
    return "nav2_failed"


class Nav2OfficeRuntime:
    def __init__(self, simulation_app, suite_path, *, out, record=False, model=None):
        self.app = simulation_app
        self.suite_path = Path(suite_path)
        self.suite = load_abc_tasks(self.suite_path)
        self.out = Path(out)
        self.out.mkdir(parents=True, exist_ok=True)
        self.model = model
        self.recorder = None
        self.latest_twist = (0.0, 0.0)
        self.latest_twist_wall = 0.0
        self.goal_handle = None
        self.result_future = None
        self.nav2_status = None
        self.node = None
        self.client = None
        self.cmd_pub = None

        import gymnasium as gym
        from rgbd_stage.randomized_office_env import RandomizedOfficeEnv

        observation = gym.spaces.Dict({
            "state": gym.spaces.Box(-1, 1, (10,), dtype=np.float32),
            "depth_history": gym.spaces.Box(0, 1, (4, 2, 120, 160), dtype=np.float32),
            "lidar_history": gym.spaces.Box(0, 1, (4, 360), dtype=np.float32),
        })
        action = gym.spaces.Box(-1, 1, (2,), dtype=np.float32)
        self.env = RandomizedOfficeEnv(
            simulation_app, self.suite["tasks"], observation, action,
            goal_mode="guided",
        )
        self.drive = self.env.drive
        self._init_ros()
        if record:
            from rgbd_stage.record_office_run import OfficeRunRecorder

            self.recorder = OfficeRunRecorder(
                self.env.stage, self.out / "office-live.mp4", self.suite["tasks"][0]["start_xy"],
                1.0 / self.env.dt,
            )

    def _init_ros(self):
        import rclpy
        from geometry_msgs.msg import Twist
        from nav2_msgs.action import ComputePathToPose, FollowPath
        from rclpy.action import ActionClient
        from rclpy.qos import qos_profile_sensor_data

        rclpy.init(args=["--ros-args", "-p", "use_sim_time:=true"])
        self.node = rclpy.create_node("office_nav2_runtime")
        self.planner_client = ActionClient(self.node, ComputePathToPose, "compute_path_to_pose")
        self.controller_client = ActionClient(self.node, FollowPath, "follow_path")
        self.cmd_pub = self.node.create_publisher(Twist, "/cmd_vel", 10)

        def on_twist(message):
            self.latest_twist = (float(message.linear.x), float(message.angular.z))
            self.latest_twist_wall = time.monotonic()

        self.node.create_subscription(Twist, "/cmd_vel", on_twist, qos_profile_sensor_data)

    def _spin(self, seconds=0.0):
        import rclpy

        deadline = time.monotonic() + max(0.05, seconds)
        while time.monotonic() < deadline:
            rclpy.spin_once(self.node, timeout_sec=0.02)

    def _advance_and_spin(self, target_s):
        deadline = time.monotonic() + 30.0
        while self.env.feedback.time_s + 1e-6 < target_s:
            self.env._advance(target_s)
            self._spin(0.01)
            if time.monotonic() >= deadline:
                raise TimeoutError("Office physics clock stopped during Nav2 control")

    def _fresh_twist(self):
        if time.monotonic() - self.latest_twist_wall > 0.6:
            return 0.0, 0.0
        return self.latest_twist

    def _wait_nav2_ready(self):
        deadline = time.monotonic() + 120.0
        while time.monotonic() < deadline:
            self._spin(0.1)
            if (
                self.planner_client.server_is_ready()
                and self.controller_client.server_is_ready()
                and self.node.count_publishers("/map") > 0
            ):
                return
            self._advance_and_spin(self.env.feedback.time_s + 0.1)
        raise TimeoutError("Nav2 action server or map publisher did not become ready")

    def _publish_initialpose(self, task, duration_s=3.0):
        import rclpy
        from geometry_msgs.msg import PoseWithCovarianceStamped
        from rclpy.qos import QoSProfile

        publisher = self.node.create_publisher(
            PoseWithCovarianceStamped, "/initialpose", QoSProfile(depth=1)
        )
        target_s = self.env.feedback.time_s + duration_s
        yaw = math.radians(task["start_yaw_deg"])
        while self.env.feedback.time_s + 1e-6 < target_s:
            message = PoseWithCovarianceStamped()
            message.header.frame_id = "map"
            message.header.stamp = self.node.get_clock().now().to_msg()
            message.pose.pose.position.x = task["start_xy"][0]
            message.pose.pose.position.y = task["start_xy"][1]
            message.pose.pose.orientation.z = math.sin(yaw / 2.0)
            message.pose.pose.orientation.w = math.cos(yaw / 2.0)
            message.pose.covariance[0] = 0.35 ** 2
            message.pose.covariance[7] = 0.35 ** 2
            message.pose.covariance[35] = 0.25 ** 2
            publisher.publish(message)
            self._advance_and_spin(self.env.feedback.time_s + self.env.dt)
        self.node.destroy_publisher(publisher)

    def _send_goal(self, task):
        import rclpy
        from geometry_msgs.msg import PoseStamped
        from nav2_msgs.action import ComputePathToPose, FollowPath

        pose = PoseStamped()
        pose.header.frame_id = "map"
        pose.header.stamp = self.node.get_clock().now().to_msg()
        pose.pose.position.x = task["goal_xy"][0]
        pose.pose.position.y = task["goal_xy"][1]
        yaw = math.radians(task["goal_yaw_deg"])
        pose.pose.orientation.z = math.sin(yaw / 2.0)
        pose.pose.orientation.w = math.cos(yaw / 2.0)
        self._advance_and_spin(self.env.feedback.time_s + 1.0)
        plan_goal = ComputePathToPose.Goal()
        plan_goal.goal = pose
        plan_goal.planner_id = "GridBased"
        plan_future = self.planner_client.send_goal_async(plan_goal)
        deadline = time.monotonic() + 30.0
        while not plan_future.done() and time.monotonic() < deadline:
            rclpy.spin_once(self.node, timeout_sec=0.05)
        plan_handle = plan_future.result() if plan_future.done() else None
        if plan_handle is None or not plan_handle.accepted:
            raise RuntimeError("Nav2 planner rejected the Office goal")
        plan_result_future = plan_handle.get_result_async()
        deadline = time.monotonic() + 30.0
        while not plan_result_future.done() and time.monotonic() < deadline:
            rclpy.spin_once(self.node, timeout_sec=0.05)
        if not plan_result_future.done():
            raise RuntimeError("Nav2 planner timed out")
        plan_result = plan_result_future.result()
        if plan_result.status != 4 or not plan_result.result.path.poses:
            raise RuntimeError(f"Nav2 planner failed with status {plan_result.status}")
        follow_goal = FollowPath.Goal()
        follow_goal.path = plan_result.result.path
        follow_goal.controller_id = "FollowPath"
        follow_future = self.controller_client.send_goal_async(follow_goal)
        deadline = time.monotonic() + 30.0
        while not follow_future.done() and time.monotonic() < deadline:
            rclpy.spin_once(self.node, timeout_sec=0.05)
        follow_handle = follow_future.result() if follow_future.done() else None
        if follow_handle is None or not follow_handle.accepted:
            raise RuntimeError("Nav2 controller rejected the Office path")
        self.goal_handle = follow_handle
        self.result_future = follow_handle.get_result_async()
        self.nav2_status = None

    def _poll_nav2(self):
        import rclpy
        from action_msgs.msg import GoalStatus

        rclpy.spin_once(self.node, timeout_sec=0.01)
        if self.result_future is not None and self.result_future.done():
            self.nav2_status = self.result_future.result().status
            if self.nav2_status != GoalStatus.STATUS_SUCCEEDED:
                self.goal_handle.cancel_goal_async()

    def _zero_command(self):
        from geometry_msgs.msg import Twist

        message = Twist()
        self.cmd_pub.publish(message)
        self.drive.command((0.0, 0.0))

    def _observe_gates(self, task, previous_xy, current_xy, elapsed_s, passes, box_side):
        cart = self.env._cart_feedback()
        for name, gate in task["gates"].items():
            if name in passes:
                continue
            fraction = gate_fraction(previous_xy, current_xy, gate)
            if fraction is None:
                continue
            crossing_s = elapsed_s + fraction * self.env.dt
            if cart is not None and "phase" in cart and name == "cart" and cart["phase"] != "cleared":
                continue
            passes[name] = crossing_s
        if box_side is None and "box" in task["gates"] and task["obstacle"] is not None:
            gate = task["gates"]["box"]
            axis = gate["axis"]
            box = task["obstacle"]["center"]
            if crosses_gate(previous_xy, current_xy, {**gate, "plane": box[axis]}):
                fraction = (box[axis] - previous_xy[axis]) / (current_xy[axis] - previous_xy[axis])
                lateral = 1 - axis
                crossing = previous_xy[lateral] + fraction * (current_xy[lateral] - previous_xy[lateral])
                signed = (crossing - box[lateral]) * gate["direction"] * (1 if axis == 0 else -1)
                box_side = "left" if signed > 0 else "right"
        return passes, box_side

    def run_episode(self, task, *, mode):
        from rgbd_stage.office_runtime import box_clearance

        if mode not in {"A", "B"}:
            raise ValueError("Nav2OfficeRuntime supports A and B modes")
        if mode == "B" and self.model is None:
            raise ValueError("B mode requires the PPO model")
        self.env.reset(options={"task_id": task["id"]})
        self.drive.command((0.0, 0.0))
        self._zero_command()
        self.goal_handle = None
        self.result_future = None
        self.nav2_status = None
        self._wait_nav2_ready()
        self._publish_initialpose(task)
        self._send_goal(task)
        if self.recorder is not None:
            self.recorder.label = "A NAV2" if mode == "A" else "B NAV2+PPO"

        previous_sample = None
        previous_xy = list(self.env.previous["xy"])
        passes = {}
        box_side = None
        path_length = 0.0
        min_box_clearance = None
        outcome = "nav2_failed"
        sample = None
        trace_path = self.out / f"{task['id']}.jsonl"
        with trace_path.open("w", encoding="utf-8") as trace:
            for step in range(1, task["max_steps"] + 1):
                self._poll_nav2()
                observation = None
                control_source = "nav2"
                if mode == "B":
                    observation = self.env._observation(self.env.previous)
                    from rgbd_stage.hybrid_office_runtime import select_hybrid_wheels

                    linear, angular = self._fresh_twist()
                    nav2_wheels = twist_to_wheels(
                        linear, angular, radius=ACTION.wheel_radius_m, track=ACTION.wheel_track_m,
                    )
                    wheels, control_source = select_hybrid_wheels(
                        self.model, observation, task, previous_xy, passes,
                        float(self.env.progress[0]), nav2_wheels,
                    )
                if mode == "A":
                    linear, angular = self._fresh_twist()
                    wheels = twist_to_wheels(
                        linear, angular, radius=ACTION.wheel_radius_m, track=ACTION.wheel_track_m,
                    )
                self.drive.command(wheels)
                target_s = self.env.start_s + step * self.env.dt
                self._advance_and_spin(target_s)
                sample = self.drive.read()
                elapsed = self.env.dt
                measure_arrival(
                    sample, previous_sample, elapsed, task["goal_xy"],
                    math.radians(task["goal_yaw_deg"]), SUCCESS,
                )
                sample["box_clearance_m"] = (
                    box_clearance(sample["xy"], task["obstacle"], self.env.cfg["robot"]["radius_m"])
                    if task["obstacle"] else None
                )
                if sample["box_clearance_m"] is not None:
                    min_box_clearance = (
                        sample["box_clearance_m"] if min_box_clearance is None
                        else min(min_box_clearance, sample["box_clearance_m"])
                    )
                path_length += math.dist(previous_xy, sample["xy"])
                passes, box_side = self._observe_gates(
                    task, previous_xy, sample["xy"], (step - 1) * self.env.dt, passes, box_side,
                )
                collision = bool(self.env.feedback.contacts)
                strict_success = not collision and evaluate_success(sample, SUCCESS) and len(passes) == len(task["gates"])
                timed_out = step >= task["max_steps"] and not collision and not strict_success
                outcome = classify_terminal(
                    collision=collision, strict_success=strict_success,
                    nav2_status=self.nav2_status, timed_out=timed_out,
                )
                row = {
                    **sample,
                    "task_id": task["id"],
                    "step": step,
                    "simulation_s": step * self.env.dt,
                    "success": strict_success,
                    "collision": collision,
                    "contacts": sorted(self.env.feedback.contacts),
                    "timed_out": timed_out,
                    "commanded_wheel_rad_s": list(wheels),
                    "control_source": control_source,
                    "ground_contact_seen": self.env.feedback.ground_contact_seen,
                    "pose_success": evaluate_success(sample, SUCCESS),
                    "gate_pass_s": dict(passes),
                    "box_side": box_side,
                    "path_length_m": path_length,
                    "min_box_clearance_m": min_box_clearance,
                    "nav2_status": self.nav2_status,
                    "target": getattr(self.env, "target_info", None),
                    "cart": self.env._cart_feedback(),
                }
                trace.write(json.dumps(row, allow_nan=False) + "\n")
                if self.recorder is not None:
                    self.recorder.frame(sample["xy"], step * self.env.dt, passes, done=strict_success)
                previous_sample = sample
                previous_xy = list(sample["xy"])
                if collision or strict_success or self.nav2_status is not None or timed_out:
                    break

        self._zero_command()
        if self.goal_handle is not None and self.nav2_status is None:
            self.goal_handle.cancel_goal_async()
            self._spin(0.2)
        if self.recorder is not None:
            self.recorder.close()
            self.recorder = None
        terminal = dict(sample or {})
        terminal.update({
            "task_id": task["id"],
            "step": step,
            "simulation_s": step * self.env.dt,
            "success": outcome == "success",
            "collision": outcome == "collision",
            "contacts": sorted(self.env.feedback.contacts),
            "timed_out": outcome == "timeout",
            "pose_success": bool(sample and evaluate_success(sample, SUCCESS)),
            "gate_pass_s": passes,
            "box_side": box_side,
            "path_length_m": path_length,
            "min_box_clearance_m": min_box_clearance,
            "nav2_success": self.nav2_status == 4,
            "nav2_status": self.nav2_status,
            "terminal_wheel_targets_rad_s": self.drive.read()["wheel_target_rad_s"],
        })
        return {
            "task_id": task["id"],
            "outcome": outcome,
            "start_xy": list(self.env.previous["xy"]) if previous_sample is None else task["start_xy"],
            "simulation_s": step * self.env.dt,
            "terminal": terminal,
        }

    def close(self):
        self._zero_command()
        if self.recorder is not None:
            self.recorder.close()
            self.recorder = None
        if self.node is not None:
            import rclpy

            self.node.destroy_node()
            rclpy.shutdown()
        self.env.close()


def write_result(path, *, suite_path, scene_path, mode, episodes, checkpoint_path=None, recording=None):
    suite_path = Path(suite_path)
    scene_path = Path(scene_path)
    payload = {
        "controller": "nav2" if mode == "A" else "hybrid",
        "mode": mode,
        "goal_mode": "final" if mode == "A" else "guided",
        "scene_sha256": hashlib.sha256(scene_path.read_bytes()).hexdigest(),
        "suite_sha256": hashlib.sha256(suite_path.read_bytes()).hexdigest(),
        "checkpoint_sha256": (
            hashlib.sha256(Path(checkpoint_path).read_bytes()).hexdigest()
            if checkpoint_path is not None else None
        ),
        "episodes": episodes,
    }
    if recording is not None:
        payload["recording"] = recording
    Path(path).write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
