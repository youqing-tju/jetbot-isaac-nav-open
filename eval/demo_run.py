#!/usr/bin/env python3
"""Demo leg runner with TRUTH RESCUE (2026-10-10 night).

Runs one measured leg while recording amcl/odom/scan.  On the odomfix scene the
/odom frame is truth to ~2-3 cm (drift 0.017 m/m), so it serves as the rescue
reference: whenever AMCL and odom disagree by more than --rescue-thresh, the
filter is re-seeded from a scan match anchored at the odom pose (full yaw
search) and the goal is re-sent.  Rescues are counted and saved in the meta.

    python3 eval/demo_run.py --goal 3.0 -2.2 --goal-yaw -0.63 --out eval/results/demo_20261010
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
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


def match_yaw(ranges, beams, px, py):
    """Position prior fixed; full-yaw grid search. Returns (fit_cm, x, y, yaw) world."""
    ang = np.linspace(-math.pi, math.pi, 360, endpoint=False)[beams]
    rr = ranges[beams]
    ok = np.isfinite(rr) & (rr > 0.05) & (rr < 20.0)
    ang, obs = ang[ok], rr[ok]
    if obs.size < 40:
        return None
    best = (99.0, 0.0)
    for dyaw in np.arange(-math.pi, math.pi, math.radians(2.0)):
        ex = expected_ranges(px, py, dyaw, ang)
        d = np.abs(ex - obs)
        d = d[np.isfinite(ex)]
        if d.size < 40:
            continue
        m = float(np.median(d))
        if m < best[0]:
            best = (m, dyaw)
    fit, wyaw = best
    for dx in np.arange(-0.15, 0.15 + 1e-9, 0.05):
        for dy in np.arange(-0.15, 0.15 + 1e-9, 0.05):
            ex = expected_ranges(px + dx, py + dy, wyaw, ang)
            d = np.abs(ex - obs)
            d = d[np.isfinite(ex)]
            if d.size < 40:
                continue
            m = float(np.median(d))
            if m < fit:
                fit, px, py = m, px + dx, py + dy
    return fit, px, py, wyaw


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--goal', type=float, nargs=2, required=True)
    ap.add_argument('--goal-yaw', type=float, default=0.0)
    ap.add_argument('--radius', type=float, default=0.35)
    ap.add_argument('--timeout', type=float, default=420.0)
    ap.add_argument('--rescue-thresh', type=float, default=0.8)
    ap.add_argument('--rescue-cooldown', type=float, default=15.0)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()

    import rclpy
    from rclpy.duration import Duration
    from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped, Twist
    from nav_msgs.msg import Odometry
    from rclpy.qos import QoSProfile, qos_profile_sensor_data
    from rclpy.time import Time
    from sensor_msgs.msg import LaserScan
    from tf2_ros import Buffer, TransformListener

    from atomlib.frames import map_to_world, world_to_map

    rclpy.init(args=['--ros-args', '-p', 'use_sim_time:=true'])
    node = rclpy.create_node('demo_run')
    state = {'amcl': [], 'odom': [], 'scan': []}

    def on_amcl(m):
        p = m.pose.pose
        yaw = math.atan2(2.0 * (p.orientation.w * p.orientation.z + p.orientation.x * p.orientation.y),
                         1.0 - 2.0 * (p.orientation.y ** 2 + p.orientation.z ** 2))
        t = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
        state['amcl'].append((t, p.position.x, p.position.y, yaw))

    def on_odom(m):
        p = m.pose.pose
        yaw = math.atan2(2.0 * (p.orientation.w * p.orientation.z + p.orientation.x * p.orientation.y),
                         1.0 - 2.0 * (p.orientation.y ** 2 + p.orientation.z ** 2))
        t = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
        state['odom'].append((t, p.position.x, p.position.y, yaw))

    def on_scan(m):
        t = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
        state['scan'].append((t, np.array(m.ranges, np.float32)))

    node.create_subscription(Odometry, '/odom', on_odom, qos_profile_sensor_data)
    node.create_subscription(LaserScan, '/scan', on_scan, qos_profile_sensor_data)
    node.create_subscription(PoseWithCovarianceStamped, '/amcl_pose', on_amcl, QoSProfile(depth=10))
    goal_pub = node.create_publisher(PoseStamped, '/goal_pose', 10)
    ipub = node.create_publisher(PoseWithCovarianceStamped, '/initialpose', QoSProfile(depth=1))
    cmd_pub = node.create_publisher(Twist, '/cmd_vel', 10)
    beams = np.arange(0, 360, 3)

    tf_buffer = Buffer()
    TransformListener(tf_buffer, node)

    def tf_fresh(max_age_s=1.5):
        try:
            tr = tf_buffer.lookup_transform('map', 'odom', Time(), timeout=Duration(seconds=0.4))
            age = (node.get_clock().now() - tr.header.stamp).nanoseconds * 1e-9
            return age <= max_age_s
        except Exception:
            return False

    def wake_if_stale():
        if tf_fresh():
            return
        print('TF stale: jiggle 0.7s @ 0.3 rad/s to wake AMCL', flush=True)
        tw = Twist()
        tw.angular.z = 0.3
        t0 = time.monotonic()
        while time.monotonic() - t0 < 0.7:
            cmd_pub.publish(tw)
            rclpy.spin_once(node, timeout_sec=0.05)
        t0 = time.monotonic()
        while time.monotonic() - t0 < 0.8:
            cmd_pub.publish(Twist())
            rclpy.spin_once(node, timeout_sec=0.05)

    gx_w, gy_w = args.goal
    gx, gy, gyaw = world_to_map(gx_w, gy_w, args.goal_yaw)
    print(f'goal world ({gx_w},{gy_w}) -> map ({gx:.3f},{gy:.3f},{math.degrees(gyaw):.1f}deg)',
          flush=True)

    def send_goal():
        msg = PoseStamped()
        msg.header.frame_id = 'map'
        msg.header.stamp = node.get_clock().now().to_msg()
        msg.pose.position.x = gx
        msg.pose.position.y = gy
        msg.pose.orientation.z = math.sin(gyaw / 2.0)
        msg.pose.orientation.w = math.cos(gyaw / 2.0)
        for _ in range(5):
            goal_pub.publish(msg)
            rclpy.spin_once(node, timeout_sec=0.2)

    def rescue(ox, oy):
        latest = state['scan'][-1][1]
        res = match_yaw(latest, beams, ox, oy)
        if res is None:
            return False
        fit, bx, by, wyaw = res
        if fit > 0.15:
            print(f'  rescue match weak ({fit * 100:.0f} cm) - skipped', flush=True)
            return False
        mx, my, myaw = world_to_map(bx, by, wyaw)
        msg = PoseWithCovarianceStamped()
        msg.header.frame_id = 'map'
        msg.header.stamp = node.get_clock().now().to_msg()
        msg.pose.pose.position.x = mx
        msg.pose.pose.position.y = my
        msg.pose.pose.orientation.z = math.sin(myaw / 2.0)
        msg.pose.pose.orientation.w = math.cos(myaw / 2.0)
        msg.pose.covariance[0] = 0.25 ** 2
        msg.pose.covariance[7] = 0.25 ** 2
        msg.pose.covariance[35] = 0.15 ** 2
        for _ in range(8):
            ipub.publish(msg)
            rclpy.spin_once(node, timeout_sec=0.1)
        print(f'  RESCUE: truth ({bx:.2f},{by:.2f},{math.degrees(wyaw):+.0f}deg, '
              f'fit {fit * 100:.0f}cm) re-seeded', flush=True)
        return True

    wake_if_stale()
    send_goal()
    print('goal sent x5', flush=True)
    start = time.monotonic()
    last_rescue = 0.0
    rescues = 0
    resent = 0
    reached = False
    while time.monotonic() - start < args.timeout:
        rclpy.spin_once(node, timeout_sec=0.5)
        if not state['amcl'] or not state['odom']:
            continue
        at, ax, ay = state['amcl'][-1][:3]
        ot, ox, oy = state['odom'][-1][:3]
        awx, awy, _ = map_to_world(ax, ay, 0.0)
        err = math.hypot(awx - ox, awy - oy)
        near_goal = math.hypot(awx - gx_w, awy - gy_w) < args.radius
        if near_goal and math.hypot(ox - gx_w, oy - gy_w) < args.radius + 0.3:
            print(f'REACHED at sim t={at:.1f} (amcl-odom err {err:.2f}m)', flush=True)
            reached = True
            break
        now = time.monotonic() - start
        if err > args.rescue_thresh and now - last_rescue > args.rescue_cooldown:
            if rescue(ox, oy):
                rescues += 1
                last_rescue = now
                send_goal()
                print(f'  goal re-sent after rescue', flush=True)
                continue
        if not reached and now > 90 * (resent + 1):
            resent += 1
            wake_if_stale()
            send_goal()
            print(f'goal re-published ({resent})', flush=True)
    settle = time.monotonic() + 2.5
    while time.monotonic() < settle:
        rclpy.spin_once(node, timeout_sec=0.5)
    node.destroy_node()
    rclpy.shutdown()

    os.makedirs(args.out, exist_ok=True)
    amcl = np.array(state['amcl'], dtype=np.float64)
    odom = np.array(state['odom'], dtype=np.float64)
    np.savez_compressed(os.path.join(args.out, 'recording.npz'),
                        amcl_t=amcl[:, 0], amcl_x=amcl[:, 1], amcl_y=amcl[:, 2], amcl_yaw=amcl[:, 3],
                        odom_t=odom[:, 0], odom_x=odom[:, 1], odom_y=odom[:, 2], odom_yaw=odom[:, 3],
                        scan_t=np.array([s[0] for s in state['scan']]),
                        ranges=np.stack([s[1] for s in state['scan']]))
    meta = {'goal_world': [gx_w, gy_w], 'goal_yaw_w': args.goal_yaw, 'radius': args.radius,
            'timeout_s': args.timeout, 'reached': reached, 'rescues': rescues,
            'n_resend': resent, 'n_amcl': int(len(amcl)), 'n_odom': int(len(odom)),
            'n_scan': len(state['scan']), 'amcl_params': 'alpha0.3 rescue_off tolerance2.0 (contrast)'}
    with open(os.path.join(args.out, 'recording.json'), 'w') as fh:
        json.dump(meta, fh, indent=2)
    print(f'saved {len(amcl)} amcl / {len(odom)} odom / {len(state["scan"])} scans, '
          f'rescues={rescues} reached={reached} -> {args.out}', flush=True)


if __name__ == '__main__':
    main()
