# -*- coding: utf-8 -*-
"""Scan-driven PPO policy runner shared by the hybrid and end-to-end nodes.

The control loop runs ON the /scan callback (10 Hz, sim time): every fresh scan
produces exactly one /cmd_vel, which keeps deployment identical to training
(rl2d/env.py steps at 10 Hz and builds observations through atomlib.obs, the same
function used here).  A wall-clock watchdog publishes a zero twist if the scan
stalls, so the robot never keeps an old velocity.

Subclasses provide the working-frame pose and the (sub-)goal; this base class
handles timing, observation building, inference and termination.

Exit codes: 0 = reached, 3 = sim-time budget exhausted, 5 = scan never arrived.
"""
from __future__ import annotations

import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan

from atomlib.constants import V_BACK, V_MAX
from atomlib.obs import build_obs

GOAL_TOL = 0.2          # arrival radius, matches rl2d/env.py and the eval judge


class PolicyRunner(Node):
    def __init__(self, name, model_path, max_sim_seconds=240.0,
                 scan_topic='/scan'):
        super().__init__(name)
        self.set_parameters([rclpy.parameter.Parameter(
            'use_sim_time', rclpy.Parameter.Type.BOOL, True)])
        from stable_baselines3 import PPO
        self.model = PPO.load(model_path, device='cpu')
        self.max_sim_seconds = max_sim_seconds

        self.ranges = None
        self.odom_pose = None
        self.odom_twist = (0.0, 0.0)
        self.t0 = None
        self.t_last = None
        self._last_scan_wall = time.monotonic()
        self._done = None

        # Sim2Sim note: the 2D training raycast has no self-returns, while the
        # Isaac /scan carries 8 constant ~0.086 m antenna returns.  Pass
        # --scan-topic /scan_filtered (nav2_factory/scan_mask.py) to match
        # the training distribution.
        self.scan_topic = scan_topic
        self.create_subscription(LaserScan, scan_topic, self.on_scan,
                                 qos_profile_sensor_data)
        self.create_subscription(Odometry, '/odom', self.on_odom,
                                 qos_profile_sensor_data)
        self.cmd_pub = self.create_publisher(Twist, '/cmd_vel', 10)
        # wall timer: fires in wall time even when the sim clock stalls
        self.watchdog = self.create_timer(1.0, self.on_watchdog)

    # ------------------------------------------------------------- subclasses
    def reference(self):
        """(x, y, yaw) of the robot in the working frame, or None if unknown."""
        raise NotImplementedError

    def goal(self):
        """(gx, gy) the policy should head for right now (working frame)."""
        raise NotImplementedError

    def final_goal(self):
        """(gx, gy) used for the arrival judgement (working frame)."""
        raise NotImplementedError

    # ---------------------------------------------------------------- callbacks
    def on_odom(self, msg):
        q = msg.pose.pose.orientation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y),
                         1 - 2 * (q.y * q.y + q.z * q.z))
        self.odom_pose = (msg.pose.pose.position.x, msg.pose.pose.position.y, yaw)
        self.odom_twist = (msg.twist.twist.linear.x, msg.twist.twist.angular.z)

    def on_watchdog(self):
        if self._done is None and time.monotonic() - self._last_scan_wall > 1.5:
            self.cmd_pub.publish(Twist())   # scan stalled: stop the motors

    @staticmethod
    def stamp_seconds(msg):
        return msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9

    def on_scan(self, msg):
        self._last_scan_wall = time.monotonic()
        if self._done is not None:
            return
        stamp = self.stamp_seconds(msg)
        if self.t0 is None:
            self.t0 = stamp
        self.t_last = stamp
        self.ranges = np.asarray(msg.ranges, dtype=np.float32)

        ref = self.reference()
        goal = self.goal()
        final = self.final_goal()
        if ref is None or goal is None or final is None:
            self.cmd_pub.publish(Twist())
            return

        dist = math.hypot(final[0] - ref[0], final[1] - ref[1])
        if dist < GOAL_TOL:
            self.finish(0, f'reached goal (dist={dist:.3f} m)')
            return
        if stamp - self.t0 > self.max_sim_seconds:
            self.finish(3, f'sim-time budget {self.max_sim_seconds:.0f} s exhausted '
                           f'(dist={dist:.3f} m)')
            return

        v, w = self.odom_twist
        obs = build_obs(self.ranges, goal[0], goal[1], ref[0], ref[1], ref[2], v, w)
        action, _ = self.model.predict(obs, deterministic=True)
        twist = Twist()
        # Reverse switch: V_BACK=0 is compatible with all static-stage weights; JETBOT_ALLOW_REVERSE=1 enables reverse.
        twist.linear.x = float(np.clip(action[0], -V_BACK, V_MAX))
        twist.angular.z = float(np.clip(action[1], -1.5, 1.5))
        self.cmd_pub.publish(twist)

    def finish(self, code, message):
        self._done = code
        for _ in range(5):
            self.cmd_pub.publish(Twist())
        print(f'[{self.get_name()}] {message}', flush=True)

    def run(self):
        deadline = time.monotonic() + 120.0
        while rclpy.ok() and self.t0 is None and time.monotonic() < deadline:
            rclpy.spin_once(self, timeout_sec=0.2)
        if self.t0 is None:
            print(f'[{self.get_name()}] no /scan received', flush=True)
            return 5
        while rclpy.ok() and self._done is None:
            rclpy.spin_once(self, timeout_sec=0.2)
        return self._done
