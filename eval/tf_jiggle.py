#!/usr/bin/env python3
"""Nudge the robot in place so odom moves and AMCL republishes map->odom.

Nav2 Humble AMCL only republishes map->odom while odom moves; on the odomfix
scene the caster no longer micro-jitters, so a stationary robot lets the TF
freeze and DWB then refuses the plan (2026-10-10/11 finding).
"""
import time
import rclpy
from geometry_msgs.msg import Twist

rclpy.init(args=['--ros-args', '-p', 'use_sim_time:=true'])
n = rclpy.create_node('tf_jiggle')
pub = n.create_publisher(Twist, '/cmd_vel', 10)
tw = Twist()
tw.angular.z = 0.35
t0 = time.monotonic()
while time.monotonic() - t0 < 0.9:
    pub.publish(tw)
    rclpy.spin_once(n, timeout_sec=0.05)
t0 = time.monotonic()
while time.monotonic() - t0 < 1.0:
    pub.publish(Twist())
    rclpy.spin_once(n, timeout_sec=0.05)
print('jiggle done')
rclpy.shutdown()
