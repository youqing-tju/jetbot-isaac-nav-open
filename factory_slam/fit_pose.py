#!/usr/bin/env python3
"""Absolute pose check for the factory: fit the live LiDAR scan against the known layout.

The scene's obstacle boxes are hard facts (from the USD / handover document), so a ray-cast fit of
/scan against them gives the robot's true pose in the *factory* frame without trusting /odom or
SLAM.  Comparing the two shows how far the Isaac odometry frame is from the scene frame.

    python3 fit_pose.py --seconds 8
"""
from __future__ import annotations

import argparse
import json
import math
import time

import numpy as np
import rclpy
from nav_msgs.msg import Odometry
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan

import verify_map

RECTS = np.array(list({**verify_map.WALLS, **verify_map.RACKS, **verify_map.OBSTACLE}.values()),
                 dtype=float)
REPORT = '/home/admin/factory_slam/logs/pose_fit.json'


def expected_ranges(x, y, yaw, angles):
    """Ray-cast the layout for every beam; returns the expected range per beam (inf = no hit)."""
    world = angles + yaw
    dx, dy = np.cos(world), np.sin(world)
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


class Fit:
    def __init__(self, angles, ranges):
        self.angles = angles
        self.ranges = ranges

    def score(self, x, y, yaw):
        expected = expected_ranges(x, y, yaw, self.angles)
        diff = np.abs(expected - self.ranges)
        diff = diff[np.isfinite(expected)]
        if diff.size < 20:
            return 99.0, int(diff.size)
        return float(np.median(diff)), int(diff.size)

    def search(self, x, y, yaw, radius, yaw_span, step, yaw_step):
        best = (99.0, 0.0, 0.0, 0.0)
        for dx in np.arange(-radius, radius + 1e-9, step):
            for dy in np.arange(-radius, radius + 1e-9, step):
                for dyaw in np.arange(-yaw_span, yaw_span + 1e-9, yaw_step):
                    err, _ = self.score(x + dx, y + dy, yaw + dyaw)
                    if err < best[0]:
                        best = (err, dx, dy, dyaw)
        return best


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--seconds', type=float, default=8.0)
    ap.add_argument('--label', default='')
    args = ap.parse_args()

    rclpy.init()
    node = rclpy.create_node('factory_pose_fit')
    state = {}

    def on_odom(msg):
        q = msg.pose.pose.orientation
        state['odom'] = (msg.pose.pose.position.x, msg.pose.pose.position.y,
                         math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z)))

    node.create_subscription(Odometry, '/odom', on_odom, qos_profile_sensor_data)
    node.create_subscription(LaserScan, '/scan', lambda m: state.__setitem__('scan', m),
                             qos_profile_sensor_data)
    deadline = time.monotonic() + args.seconds
    while ('odom' not in state or 'scan' not in state) and time.monotonic() < deadline:
        rclpy.spin_once(node, timeout_sec=.1)
    if 'odom' not in state or 'scan' not in state:
        node.destroy_node(), rclpy.shutdown()
        raise SystemExit('no /odom or /scan received')

    ox, oy, oyaw = state['odom']
    scan = state['scan']
    ranges = np.asarray(scan.ranges, dtype=float)
    angles = scan.angle_min + np.arange(ranges.size) * scan.angle_increment
    keep = np.isfinite(ranges) & (ranges > 0.25) & (ranges < 11.0)
    fit = Fit(angles[keep], ranges[keep])

    raw, beams = fit.score(ox, oy, oyaw)
    coarse = fit.search(ox, oy, oyaw, 1.5, 0.30, 0.25, 0.05)
    _, dx, dy, dyaw = coarse
    fine = fit.search(ox + dx, oy + dy, oyaw + dyaw, 0.25, 0.05, 0.05, 0.01)
    err, fdx, fdy, fdyaw = fine
    dx, dy, dyaw = dx + fdx, dy + fdy, dyaw + fdyaw

    result = {
        'label': args.label,
        'beams_used': beams,
        'odom_pose': {'x': round(ox, 4), 'y': round(oy, 4), 'yaw_deg': round(math.degrees(oyaw), 3)},
        'scene_pose': {'x': round(ox + dx, 4), 'y': round(oy + dy, 4),
                       'yaw_deg': round(math.degrees(oyaw + dyaw), 3)},
        'odom_to_scene': {'dx': round(dx, 4), 'dy': round(dy, 4), 'dyaw_deg': round(math.degrees(dyaw), 3)},
        'median_range_error_m': {'at_odom_pose': round(raw, 4), 'at_fitted_pose': round(err, 4)},
    }
    with open(REPORT, 'w') as fh:
        json.dump(result, fh, indent=2)

    print(f"odom pose   : x={ox:+.3f} y={oy:+.3f} yaw={math.degrees(oyaw):+7.1f} deg")
    print(f"scene pose  : x={ox+dx:+.3f} y={oy+dy:+.3f} yaw={math.degrees(oyaw+dyaw):+7.1f} deg")
    print(f"odom->scene : dx={dx:+.3f} m  dy={dy:+.3f} m  dyaw={math.degrees(dyaw):+.1f} deg")
    print(f"scan vs layout median error: {raw*100:.1f} cm at the odom pose -> "
          f"{err*100:.1f} cm at the fitted pose  ({beams} beams)")
    print(f"report      : {REPORT}")
    node.destroy_node()
    rclpy.shutdown()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
