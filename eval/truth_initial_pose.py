#!/usr/bin/env python3
"""Publish /initialpose seeded by SCAN-MATCH TRUTH (2026-10-10 re-verify protocol).

The Isaac spawn yaw is not trustworthy (the odomfix scene removed the -14.5 deg
artifact, but we verify instead of assume): grab one /scan, match it against the
scene geometry near the spawn prior, convert the true world pose to the map frame,
and publish it as AMCL's initial pose with the acceptance covariance (0.35/0.35/0.25).

    python3 eval/truth_initial_pose.py            # full yaw search at spawn prior
    python3 eval/truth_initial_pose.py --x 1.0 --y -2.0 --yaw-cov 0.5
"""
from __future__ import annotations

import argparse
import math
import sys
import time

import numpy as np

REPO = '/home/admin/jetbot-isaac-nav'
sys.path.insert(0, REPO)
sys.path.insert(0, '/home/admin/factory_slam')

import verify_map  # noqa: E402

RECTS = np.array(list({**verify_map.WALLS, **verify_map.RACKS, **verify_map.OBSTACLE}.values()),
                 dtype=float)


def expected_ranges(x, y, yaw, angles):
    w = angles + yaw
    dx, dy = np.cos(w), np.sin(w)
    dx = np.where(np.abs(dx) < 1e-9, 1e-9, dx)
    dy = np.where(np.abs(dy) < 1e-9, 1e-9, dy)
    best = np.full(angles.shape, np.inf)
    for x0, x1, y0, y1 in RECTS:
        tx = np.sort(np.stack([(x0 - x) / dx, (x1 - x) / dx]), axis=0)
        ty = np.sort(np.stack([(y0 - y) / dy, (y1 - y) / dy]), axis=0)
        tmin = np.maximum(tx[0], ty[0])
        tmax = np.minimum(tx[1], ty[1])
        hit = (tmax >= tmin) & (tmin > 0.05)
        best = np.where(hit, np.minimum(best, tmin), best)
    return best


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--x', type=float, default=0.0, help='world prior x [m]')
    ap.add_argument('--y', type=float, default=0.0, help='world prior y [m]')
    ap.add_argument('--pos-radius', type=float, default=0.35)
    ap.add_argument('--pos-step', type=float, default=0.05)
    ap.add_argument('--yaw-step-deg', type=float, default=2.0)
    ap.add_argument('--yaw-cov', type=float, default=0.25)
    ap.add_argument('--xy-cov', type=float, default=0.35)
    ap.add_argument('--publish-seconds', type=float, default=2.0)
    args = ap.parse_args()

    import rclpy
    from geometry_msgs.msg import PoseWithCovarianceStamped
    from rclpy.qos import QoSProfile, qos_profile_sensor_data
    from sensor_msgs.msg import LaserScan
    from atomlib.frames import world_to_map

    rclpy.init(args=['--ros-args', '-p', 'use_sim_time:=true'])
    node = rclpy.create_node('truth_initial_pose')
    box = {}
    node.create_subscription(LaserScan, '/scan',
                             lambda m: box.setdefault('r', np.array(m.ranges, np.float32)),
                             qos_profile_sensor_data)
    while 'r' not in box:
        rclpy.spin_once(node, timeout_sec=1.0)
    ranges = box['r']

    beams = np.arange(0, 360, 3)
    ang = np.linspace(-math.pi, math.pi, 360, endpoint=False)[beams]
    rr = ranges[beams]
    ok = np.isfinite(rr) & (rr > 0.05) & (rr < 20.0)
    ang, obs = ang[ok], rr[ok]

    best = (99.0, args.x, args.y, 0.0)
    for dx in np.arange(-args.pos_radius, args.pos_radius + 1e-9, args.pos_step):
        for dy in np.arange(-args.pos_radius, args.pos_radius + 1e-9, args.pos_step):
            px, py = args.x + dx, args.y + dy
            ex = expected_ranges(px, py, 0.0, ang)
            d = np.abs(ex - obs)
            d = d[np.isfinite(ex)]
            if d.size < 30:
                continue
            m = float(np.median(d))
            if m < best[0]:
                best = (m, px, py, 0.0)
    m0, bx, by, _ = best
    besty = (m0, 0.0)
    for dyaw in np.arange(-math.pi, math.pi, math.radians(args.yaw_step_deg)):
        ex = expected_ranges(bx, by, dyaw, ang)
        d = np.abs(ex - obs)
        d = d[np.isfinite(ex)]
        if d.size < 30:
            continue
        m = float(np.median(d))
        if m < besty[0]:
            besty = (m, dyaw)
    fit, wyaw = besty
    # refine position once more at the found yaw
    best = (99.0, bx, by)
    for dx in np.arange(-0.15, 0.15 + 1e-9, 0.03):
        for dy in np.arange(-0.15, 0.15 + 1e-9, 0.03):
            ex = expected_ranges(bx + dx, by + dy, wyaw, ang)
            d = np.abs(ex - obs)
            d = d[np.isfinite(ex)]
            if d.size < 30:
                continue
            m = float(np.median(d))
            if m < best[0]:
                best = (m, bx + dx, by + dy)
    fit, bx, by = best
    print(f'truth pose (world): ({bx:.3f}, {by:.3f}) yaw {math.degrees(wyaw):+.1f} deg, '
          f'median fit {fit * 100:.1f} cm', flush=True)

    mx, my, myaw = world_to_map(bx, by, wyaw)
    print(f'truth pose (map):   ({mx:.3f}, {my:.3f}) yaw {math.degrees(myaw):+.1f} deg', flush=True)

    pub = node.create_publisher(PoseWithCovarianceStamped, '/initialpose', QoSProfile(depth=1))
    latest = {}
    node.create_subscription(PoseWithCovarianceStamped, '/amcl_pose',
                             lambda m: latest.setdefault('p', m), QoSProfile(depth=1))
    msg = PoseWithCovarianceStamped()
    msg.header.frame_id = 'map'
    msg.pose.pose.position.x = mx
    msg.pose.pose.position.y = my
    msg.pose.pose.orientation.z = math.sin(myaw / 2.0)
    msg.pose.pose.orientation.w = math.cos(myaw / 2.0)
    msg.pose.covariance[0] = args.xy_cov ** 2
    msg.pose.covariance[7] = args.xy_cov ** 2
    msg.pose.covariance[35] = args.yaw_cov ** 2
    deadline = time.monotonic() + args.publish_seconds
    while time.monotonic() < deadline:
        msg.header.stamp = node.get_clock().now().to_msg()
        pub.publish(msg)
        rclpy.spin_once(node, timeout_sec=0.2)
    deadline = time.monotonic() + 5.0
    while 'p' not in latest and time.monotonic() < deadline:
        rclpy.spin_once(node, timeout_sec=0.2)
    if 'p' in latest:
        c = latest['p'].pose.covariance
        print(f'amcl answered: cov x={c[0]:.4f} y={c[7]:.4f} yaw={c[35]:.4f}')
    else:
        print('WARNING: no /amcl_pose answer')
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
