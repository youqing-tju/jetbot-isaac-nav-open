"""RL local navigation node.

Workflow:
1. Subscribe to /goal_pose (rviz "2D Goal Pose" or benchmark publication);
2. Request global path via planner_server ComputePathToPose (reuse Nav2 global planning);
3. 10 Hz control loop: choose lookahead point on global path as local goal,
   build observation matching training, run PPO policy and publish /cmd_vel;
4. Publish result to /rl_nav/result on arrival / timeout / stall (benchmark summary).
"""

import json
import math

import numpy as np
import rclpy
from action_msgs.msg import GoalStatus
from geometry_msgs.msg import PoseStamped, Twist
from nav2_msgs.action import ComputePathToPose
from nav_msgs.msg import Odometry
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan
from std_msgs.msg import String

from .observation import build_observation

LOOKAHEAD_DIST = 0.6       # Local goal lookahead (m)
GOAL_TOL = 0.25
CONTROL_PERIOD = 0.1       # 10Hz
MAX_EPISODE_TIME = 120.0   # Hard episode timeout (s)
STALL_TIME = 8.0           # Displacement stall duration threshold (s)
STALL_DIST = 0.05


def _yaw_from_quat(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


class RLControllerNode(Node):
    def __init__(self):
        super().__init__("rl_controller")
        self.declare_parameter("model_path", "")
        self.declare_parameter("max_episode_time", MAX_EPISODE_TIME)

        model_path = self.get_parameter("model_path").get_parameter_value().string_value
        if not model_path:
            raise RuntimeError("model_path parameter required (SB3 .zip weights)")
        from stable_baselines3 import PPO

        self.policy = PPO.load(model_path)
        self.get_logger().info(f"Policy loaded: {model_path}")

        self.scan = None
        self.odom = None
        self.plan = None            # [(x, y), ...] global path (odom frame)
        self.goal = None            # (x, y) final goal
        self.t_start = None
        self._last_progress_xy = None
        self._stall_since = None

        self.create_subscription(LaserScan, "/scan", self._on_scan, qos_profile_sensor_data)
        self.create_subscription(Odometry, "/odom", self._on_odom, 10)
        self.create_subscription(PoseStamped, "/goal_pose", self._on_goal, 10)
        self.cmd_pub = self.create_publisher(Twist, "/cmd_vel", 10)
        self.result_pub = self.create_publisher(String, "/rl_nav/result", 10)
        self.plan_client = ActionClient(self, ComputePathToPose, "compute_path_to_pose")
        self.create_timer(CONTROL_PERIOD, self._control_loop)

    # ---------------- Callbacks ----------------

    def _on_scan(self, msg):
        self.scan = np.asarray(msg.ranges, dtype=np.float32)

    def _on_odom(self, msg):
        p = msg.pose.pose.position
        self.odom = (np.array([p.x, p.y]), _yaw_from_quat(msg.pose.pose.orientation),
                     msg.twist.twist.linear.x, msg.twist.twist.angular.z)

    def _on_goal(self, msg):
        """New goal received: request global path then enter tracking state."""
        self.goal = (msg.pose.position.x, msg.pose.position.y)
        self.t_start = self.get_clock().now()
        self._last_progress_xy = None
        self._stall_since = None
        self.get_logger().info(f"Received goal {self.goal}; requesting global path")

        req = ComputePathToPose.Goal()
        req.goal = msg
        req.use_start = False
        self.plan_client.wait_for_server()
        future = self.plan_client.send_goal_async(req)
        future.add_done_callback(self._on_plan_response)

    def _on_plan_response(self, future):
        goal_handle = future.result()
        if not goal_handle.accepted:
            self.get_logger().warn("planner_server rejected the path request")
            self._finish("rejected")
            return
        result_future = goal_handle.get_result_async()
        result_future.add_done_callback(self._on_plan_result)

    def _on_plan_result(self, future):
        result = future.result()
        if result.status != GoalStatus.STATUS_SUCCEEDED:
            self.get_logger().warn(f"Global planning failed,status={result.status}")
            self._finish("plan_failed")
            return
        self.plan = [(p.pose.position.x, p.pose.position.y) for p in result.result.path.poses]
        self.get_logger().info(f"Global path received, {len(self.plan)} waypoints")

    # ---------------- Control loop ----------------

    def _control_loop(self):
        if self.goal is None or self.plan is None or self.odom is None or self.scan is None:
            return
        robot_xy, yaw, v, w = self.odom
        elapsed = (self.get_clock().now() - self.t_start).nanoseconds * 1e-9

        dist_goal = float(np.linalg.norm(np.asarray(self.goal) - robot_xy))
        if dist_goal < GOAL_TOL:
            self._finish("success")
            return
        if elapsed > self.get_parameter("max_episode_time").value:
            self._finish("timeout")
            return
        if self._is_stalled(robot_xy):
            self._finish("stalled")
            return

        local_goal = self._lookahead_point(robot_xy)
        obs = build_observation(self.scan, robot_xy, yaw, local_goal, v, w)
        action, _ = self.policy.predict(obs, deterministic=True)

        cmd = Twist()
        cmd.linear.x = float(np.clip(action[0], 0.0, 0.26))   # No reverse in deployment
        cmd.angular.z = float(np.clip(action[1], -2.0, 2.0))
        self.cmd_pub.publish(cmd)

    def _lookahead_point(self, robot_xy):
        """Farthest point within LOOKAHEAD_DIST on global path; use final goal when near it."""
        best = self.plan[-1]
        for pt in reversed(self.plan):
            if np.linalg.norm(np.asarray(pt) - robot_xy) >= LOOKAHEAD_DIST:
                best = pt
                break
        return best

    def _is_stalled(self, robot_xy):
        if self._last_progress_xy is None:
            self._last_progress_xy = robot_xy.copy()
            self._stall_since = self.get_clock().now()
            return False
        if np.linalg.norm(robot_xy - self._last_progress_xy) > STALL_DIST:
            self._last_progress_xy = robot_xy.copy()
            self._stall_since = self.get_clock().now()
            return False
        stalled_for = (self.get_clock().now() - self._stall_since).nanoseconds * 1e-9
        return stalled_for > STALL_TIME

    def _finish(self, outcome: str):
        elapsed = (self.get_clock().now() - self.t_start).nanoseconds * 1e-9 if self.t_start else 0.0
        self.result_pub.publish(String(data=json.dumps({
            "outcome": outcome, "duration": elapsed, "goal": list(self.goal) if self.goal else None,
        })))
        self.get_logger().info(f"Navigation ended: {outcome} ({elapsed:.1f}s)")
        self.cmd_pub.publish(Twist())  # Stop robot
        self.goal = None
        self.plan = None


def main():
    rclpy.init()
    node = RLControllerNode()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()
