#!/usr/bin/env python3
"""Recorder + judge for the Isaac-side policy deployment runs (2026-10-11).

Runs alongside nav_rl/{e2e,hybrid}_planner.py (which drives /cmd_vel) and logs
/odom + /scan.  The JetBot antenna self-returns (beams 24-27, 332-335 at a
constant ~0.086 m) are masked before any clearance metric, otherwise min-range
is meaningless (same mask as nav2_factory/scan_mask.py).

    python3 eval/isaac_policy_eval.py --goal-world 7.2 2.3 --tag isaac_C_run1

Records until SIGINT, or --max-sim-seconds of SIM time.  Writes
eval/results/isaac_<tag>.csv and prints a summary on exit:
reached / end error (world, truth ~ odom on the odomfix scene) / min clearance /
sim duration / steps / collisions (clearance <= robot radius).
"""
from __future__ import annotations

import argparse
import csv
import math
import os
import signal
import sys
import time

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

MASK_BEAMS = np.array([24, 25, 26, 27, 332, 333, 334, 335])
ROBOT_RADIUS = 0.12
# Arrival threshold: primary 0.35 m (matches phase-two acceptance). 0.2 is only for comparison with 2D evaluation.
# Write both into the summary to avoid three answers for one dataset (Nav2 xy_goal_tolerance=0.15
# / old script value 0.2 / report threshold 0.35).
GOAL_TOL_DEFAULT = 0.35
GOAL_TOL_HIST = 0.2


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--goal-world', nargs=2, type=float, required=True)
    ap.add_argument('--tag', required=True)
    ap.add_argument('--max-sim-seconds', type=float, default=300.0)
    ap.add_argument('--goal-tol', type=float, default=GOAL_TOL_DEFAULT,
                    help='Primary criterion (default 0.35, matching phase-two acceptance)')
    ap.add_argument('--out-dir', default=os.path.join(REPO, 'eval', 'results'))
    args = ap.parse_args()

    import rclpy
    from atomlib.frames import map_to_world
    from nav_msgs.msg import Odometry
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import LaserScan

    rclpy.init(args=['--ros-args', '-p', 'use_sim_time:=true'])
    node = rclpy.create_node('isaac_policy_eval')
    state = {'rows': [], 't0': None, 't_end': None, 'min_clear': math.inf,
             'collided': False, 'amcl': None, 'last_amcl': None, 'last_odom': None}

    mask = np.ones(360, dtype=bool)
    mask[MASK_BEAMS] = False

    def on_amcl(m):
        # AMCL-reported pose (map) -> world for comparison with odom ground truth (endpoint error decomposition).
        p = m.pose.pose
        mx, my = p.position.x, p.position.y
        wx, wy, _ = map_to_world(mx, my, 0.0)
        state['last_amcl'] = (float(wx), float(wy))

    def on_scan(m):
        r = np.asarray(m.ranges, dtype=float)
        if r.shape[0] != 360:
            return
        rr = r[mask]
        rr = rr[np.isfinite(rr) & (rr > 0.03)]
        if rr.size:
            c = float(rr.min())
            state['min_clear'] = min(state['min_clear'], c)
            if c <= ROBOT_RADIUS:
                state['collided'] = True

    def on_odom(m):
        p = m.pose.pose
        q = p.orientation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y),
                         1 - 2 * (q.y * q.y + q.z * q.z))
        t = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
        if state['t0'] is None:
            state['t0'] = t
        state['t_end'] = t
        state['last_odom'] = (float(p.position.x), float(p.position.y))
        am = state['last_amcl'] or (float('nan'), float('nan'))
        state['rows'].append((t, p.position.x, p.position.y, yaw, am[0], am[1],
                              state['min_clear'] if math.isfinite(state['min_clear']) else 99.0))

    node.create_subscription(Odometry, '/odom', on_odom, qos_profile_sensor_data)
    node.create_subscription(LaserScan, '/scan', on_scan, qos_profile_sensor_data)
    from geometry_msgs.msg import PoseWithCovarianceStamped
    from rclpy.qos import QoSProfile
    node.create_subscription(PoseWithCovarianceStamped, '/amcl_pose', on_amcl,
                             QoSProfile(depth=10))

    stop = {'flag': False}
    signal.signal(signal.SIGINT, lambda *_: stop.__setitem__('flag', True))
    signal.signal(signal.SIGTERM, lambda *_: stop.__setitem__('flag', True))

    print(f'[isaac_eval] recording -> eval/results/isaac_{args.tag}.csv '
          f'(goal world {args.goal_world})', flush=True)
    while not stop['flag']:
        rclpy.spin_once(node, timeout_sec=0.2)
        if state['t0'] is not None and state['t_end'] - state['t0'] > args.max_sim_seconds:
            break
    node.destroy_node()
    rclpy.shutdown()

    rows = state['rows']
    if not rows:
        print('[isaac_eval] no odom data; nothing written')
        return 1
    os.makedirs(args.out_dir, exist_ok=True)
    path = os.path.join(args.out_dir, f'isaac_{args.tag}.csv')
    with open(path, 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['t_sim', 'x', 'y', 'yaw', 'amcl_x', 'amcl_y', 'min_clear'])
        w.writerows(rows)

    gx, gy = args.goal_world
    ex, ey = rows[-1][1], rows[-1][2]
    end_err = math.hypot(ex - gx, ey - gy)
    dur = state['t_end'] - state['t0']
    amcl_delta = None
    if state['last_amcl'] and state['last_odom']:
        amcl_delta = math.hypot(state['last_amcl'][0] - state['last_odom'][0],
                                state['last_amcl'][1] - state['last_odom'][1])
    summary = {
        'tag': args.tag,
        'goal_world': [gx, gy],
        'tol_used': args.goal_tol,
        'reached': bool(end_err < args.goal_tol),
        'reached_0.35': bool(end_err < 0.35),
        'reached_0.2': bool(end_err < 0.2),
        'end_err_m': round(end_err, 3),
        'end_xy': [round(ex, 3), round(ey, 3)],
        'min_clear_m': round(state['min_clear'], 3) if math.isfinite(state['min_clear']) else None,
        'collision': bool(state['collided']),
        'sim_seconds': round(dur, 2),
        'odom_samples': len(rows),
        'amcl_vs_odom_end_m': round(amcl_delta, 3) if amcl_delta is not None else None,
    }
    import json
    with open(path.replace('.csv', '_summary.json'), 'w') as fh:
        json.dump(summary, fh, indent=2)
    print('[isaac_eval] ' + json.dumps(summary), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
