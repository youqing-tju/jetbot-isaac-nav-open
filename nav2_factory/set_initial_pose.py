# -*- coding: utf-8 -*-
"""Publish /initialpose for AMCL using WORLD-frame coordinates.

AMCL expects the pose in the map frame; the factory world<->map transform lives in
atomlib.frames, so callers can stay in the scene frame used by episodes.yaml.

    python3 nav2_factory/set_initial_pose.py 0.0 -2.2 --yaw 0.0

Publishes for a couple of seconds (AMCL only applies the pose when its filter is
up), then listens to /amcl_pose briefly and prints the resulting covariance so the
caller can judge convergence.  Exit code is 0 when AMCL answered at all.
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import rclpy
from geometry_msgs.msg import PoseWithCovarianceStamped
from rclpy.qos import QoSProfile

from atomlib.frames import world_to_map


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('x', type=float)
    ap.add_argument('y', type=float)
    ap.add_argument('--yaw', type=float, default=0.0, help='world-frame yaw [rad]')
    ap.add_argument('--yaw-cov', type=float, default=0.25,
                    help='initial yaw std [rad]; 0.25 was validated for the phase-2 '
                         'acceptance, 0.5 covers the ~12 deg random spawn-settle yaw '
                         'transient that odom does not report (2026-10-10 demo finding)')
    ap.add_argument('--publish-seconds', type=float, default=3.0)
    ap.add_argument('--listen-seconds', type=float, default=5.0)
    args = ap.parse_args()

    mx, my, myaw = world_to_map(args.x, args.y, args.yaw)
    # use_sim_time: the whole chain runs on the sim clock; a wall-stamped
    # /initialpose makes AMCL extrapolate and can reset the filter at the
    # wrong moment (seen 2026-10-10 demo: phantom wall-time burst).
    rclpy.init(args=['--ros-args', '-p', 'use_sim_time:=true'])
    node = rclpy.create_node('factory_set_initial_pose')
    pub = node.create_publisher(PoseWithCovarianceStamped, '/initialpose',
                                QoSProfile(depth=1))

    msg = PoseWithCovarianceStamped()
    msg.header.frame_id = 'map'
    msg.pose.pose.position.x = mx
    msg.pose.pose.position.y = my
    msg.pose.pose.orientation.z = math.sin(myaw / 2.0)
    msg.pose.pose.orientation.w = math.cos(myaw / 2.0)
    # Deliberately NOT tiny: a near-zero covariance collapses the particle cloud
    # to a point, and the filter can never recover when the Isaac odom drifts
    # (measured ~1.7m over a 7m leg). A healthy initial spread lets AMCL keep
    # competing hypotheses alive and re-converge by scan matching.
    msg.pose.covariance[0] = 0.35 ** 2
    msg.pose.covariance[7] = 0.35 ** 2
    msg.pose.covariance[35] = args.yaw_cov ** 2

    latest = {}

    def on_amcl(m):
        latest['pose'] = m

    node.create_subscription(PoseWithCovarianceStamped, '/amcl_pose', on_amcl,
                             QoSProfile(depth=1))

    deadline = time.monotonic() + args.publish_seconds
    while time.monotonic() < deadline:
        msg.header.stamp = node.get_clock().now().to_msg()
        pub.publish(msg)
        rclpy.spin_once(node, timeout_sec=0.2)

    deadline = time.monotonic() + args.listen_seconds
    while 'pose' not in latest and time.monotonic() < deadline:
        rclpy.spin_once(node, timeout_sec=0.2)

    ok = 'pose' in latest
    if ok:
        cov = latest['pose'].pose.covariance
        print(f'amcl_pose covariance: x={cov[0]:.4f} y={cov[7]:.4f} yaw={cov[35]:.4f}')
    else:
        print('WARNING: no /amcl_pose answer; is AMCL active?', flush=True)
    print(f'initial pose published: world ({args.x:.3f}, {args.y:.3f}, {args.yaw:.3f}) '
          f'-> map ({mx:.3f}, {my:.3f}, {myaw:.3f})')
    node.destroy_node()
    rclpy.shutdown()
    return 0 if ok else 1


if __name__ == '__main__':
    raise SystemExit(main())
