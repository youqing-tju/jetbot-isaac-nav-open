#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Read Isaac simulation time from ROS /clock (timeline.get_current_time() returned 0 locally).

ROS 2 bridge /clock is published by IsaacReadSimulationTime and equals simulation time.
"""
from __future__ import annotations

import threading
import time


class RosClock:
    def __init__(self, topic='/clock', timeout_s=5.0):
        self.t = None
        self.node = None
        self._thread = None
        try:
            import rclpy
            from rosgraph_msgs.msg import Clock as ClockMsg
            rclpy.init(args=None)
            self.node = rclpy.create_node('jetbot_rgb_clock')
            self.node.create_subscription(
                ClockMsg, topic,
                lambda msg: setattr(self, 't', msg.clock.sec + msg.clock.nanosec / 1e9), 10)
            self._thread = threading.Thread(target=rclpy.spin, args=(self.node,), daemon=True)
            self._thread.start()
            deadline = time.time() + timeout_s
            while self.t is None and time.time() < deadline:
                time.sleep(0.05)
        except Exception as exc:
            print(f'ROS_CLOCK_INIT_FAILED: {exc}', flush=True)
            self.node = None

    def now(self):
        return self.t

    def close(self):
        try:
            if self.node is not None:
                self.node.destroy_node()
                import rclpy
                rclpy.shutdown()
        except Exception:
            pass
