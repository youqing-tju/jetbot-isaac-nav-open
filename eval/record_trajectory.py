# -*- coding: utf-8 -*-
"""Record the measured leg of an episode: /odom + /scan -> CSV at odom rate.

The Isaac odom frame is offset from the factory world frame.  Because episodes are
teleport-free (Nav2 first drives the robot to the episode start), the offset is
recovered at runtime: pass --anchor-world with the KNOWN world pose of the robot at
record start; the first /odom sample defines the rigid odom->world transform that
is then applied to every sample.  CSV columns:

    t_sim, x, y, yaw, v, w, min_scan      (x/y/yaw in the WORLD frame)

Stop with SIGINT/SIGTERM (or --max-sim-seconds): the CSV is flushed either way.

    python3 eval/record_trajectory.py --out run.csv --anchor-world 0.0 -2.2 0.0
"""
from __future__ import annotations

import argparse
import csv
import math
import os
import signal
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import rclpy
from nav_msgs.msg import Odometry
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan

from atomlib.se2 import compose as se2_compose, inv as se2_inv


def odom_pose(msg):
    q = msg.pose.pose.orientation
    yaw = math.atan2(2 * (q.w * q.z + q.x * q.y),
                     1 - 2 * (q.y * q.y + q.z * q.z))
    return (msg.pose.pose.position.x, msg.pose.pose.position.y, yaw)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', required=True)
    ap.add_argument('--anchor-world', nargs=3, type=float, required=True,
                    metavar=('X', 'Y', 'YAW'),
                    help='known world pose of the robot at record start')
    ap.add_argument('--max-sim-seconds', type=float, default=0.0,
                    help='stop automatically after this much sim time (0 = never)')
    args = ap.parse_args()
    state = {'min_scan': 12.0, 't_wo': None, 't0': None, 'rows': 0}
    stop = {'flag': False}

    rclpy.init()
    node = rclpy.create_node('factory_record_trajectory')

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    fh = open(args.out, 'w', newline='', encoding='utf-8')
    writer = csv.writer(fh)
    writer.writerow(['t_sim', 'x', 'y', 'yaw', 'v', 'w', 'min_scan'])

    anchor = tuple(args.anchor_world)

    def on_scan(msg):
        finite = [r for r in msg.ranges if math.isfinite(r) and r >= msg.range_min]
        state['min_scan'] = min(finite) if finite else 12.0

    def on_odom(msg):
        stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        pose = odom_pose(msg)
        if state['t_wo'] is None:
            # T_wo = anchor_world * inv(first_odom)
            state['t_wo'] = se2_compose(anchor, se2_inv(pose))
            state['t0'] = stamp
        wx, wy, wyaw = se2_compose(state['t_wo'], pose)
        writer.writerow([f'{stamp:.3f}', f'{wx:.4f}', f'{wy:.4f}', f'{wyaw:.4f}',
                         f'{msg.twist.twist.linear.x:.4f}',
                         f'{msg.twist.twist.angular.z:.4f}',
                         f'{state["min_scan"]:.4f}'])
        state['rows'] += 1
        if state['rows'] % 20 == 0:
            fh.flush()
        if args.max_sim_seconds and stamp - state['t0'] > args.max_sim_seconds:
            stop['flag'] = True

    node.create_subscription(LaserScan, '/scan', on_scan, qos_profile_sensor_data)
    node.create_subscription(Odometry, '/odom', on_odom, qos_profile_sensor_data)

    def on_signal(*_):
        stop['flag'] = True

    signal.signal(signal.SIGINT, on_signal)
    signal.signal(signal.SIGTERM, on_signal)

    while rclpy.ok() and not stop['flag']:
        rclpy.spin_once(node, timeout_sec=0.2)
    fh.flush()
    fh.close()
    print(f'recorded {state["rows"]} samples -> {args.out}', flush=True)
    node.destroy_node()
    rclpy.shutdown()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
