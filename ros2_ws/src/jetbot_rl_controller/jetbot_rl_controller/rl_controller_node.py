"""RL 局部导航节点。

工作方式：
1. 订阅 /goal_pose（rviz 的 "2D Goal Pose" 或 benchmark 脚本发布）；
2. 调 planner_server 的 ComputePathToPose 拿全局路径（沿用 Nav2 全局规划，不重新发明轮子）；
3. 10Hz 控制循环：在全局路径上取 lookahead 点作为局部目标，
   构建与训练一致的观测喂给 PPO 策略，输出 /cmd_vel；
4. 到达 / 超时 / 卡死时发布结果到 /rl_nav/result（benchmark 汇总用）。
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

LOOKAHEAD_DIST = 0.6       # 局部目标 lookahead（m）
GOAL_TOL = 0.25
CONTROL_PERIOD = 0.1       # 10Hz
MAX_EPISODE_TIME = 120.0   # 单局硬超时（s）
STALL_TIME = 8.0           # 位移停滞判定时长（s）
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
            raise RuntimeError("必须提供 model_path 参数（SB3 .zip 权重）")
        from stable_baselines3 import PPO

        self.policy = PPO.load(model_path)
        self.get_logger().info(f"策略已加载: {model_path}")

        self.scan = None
        self.odom = None
        self.plan = None            # [(x, y), ...] 全局路径（odom 系）
        self.goal = None            # (x, y) 最终目标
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

    # ---------------- 回调 ----------------

    def _on_scan(self, msg):
        self.scan = np.asarray(msg.ranges, dtype=np.float32)

    def _on_odom(self, msg):
        p = msg.pose.pose.position
        self.odom = (np.array([p.x, p.y]), _yaw_from_quat(msg.pose.pose.orientation),
                     msg.twist.twist.linear.x, msg.twist.twist.angular.z)

    def _on_goal(self, msg):
        """收到新目标：请求全局路径，随后进入跟踪状态。"""
        self.goal = (msg.pose.position.x, msg.pose.position.y)
        self.t_start = self.get_clock().now()
        self._last_progress_xy = None
        self._stall_since = None
        self.get_logger().info(f"收到目标 {self.goal}，请求全局路径")

        req = ComputePathToPose.Goal()
        req.goal = msg
        req.use_start = False
        self.plan_client.wait_for_server()
        future = self.plan_client.send_goal_async(req)
        future.add_done_callback(self._on_plan_response)

    def _on_plan_response(self, future):
        goal_handle = future.result()
        if not goal_handle.accepted:
            self.get_logger().warn("planner_server 拒绝了路径请求")
            self._finish("rejected")
            return
        result_future = goal_handle.get_result_async()
        result_future.add_done_callback(self._on_plan_result)

    def _on_plan_result(self, future):
        result = future.result()
        if result.status != GoalStatus.STATUS_SUCCEEDED:
            self.get_logger().warn(f"全局规划失败，status={result.status}")
            self._finish("plan_failed")
            return
        self.plan = [(p.pose.position.x, p.pose.position.y) for p in result.result.path.poses]
        self.get_logger().info(f"全局路径到手，{len(self.plan)} 个路点")

    # ---------------- 控制循环 ----------------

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
        cmd.linear.x = float(np.clip(action[0], 0.0, 0.26))   # 部署不倒退
        cmd.angular.z = float(np.clip(action[1], -2.0, 2.0))
        self.cmd_pub.publish(cmd)

    def _lookahead_point(self, robot_xy):
        """全局路径上距机器人 LOOKAHEAD_DIST 的最远点；快到终点时直接给终点。"""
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
        self.get_logger().info(f"导航结束: {outcome} ({elapsed:.1f}s)")
        self.cmd_pub.publish(Twist())  # 停车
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
