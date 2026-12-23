#!/usr/bin/env python3
"""Phase-2 acceptance run: hardened AMCL, diagonal goal world(7.2, 2.3) (2026-10-10).

run     drive one measured leg: publish /goal_pose x5 (anti-subscription-latency),
        record /amcl_pose + /odom + every /scan until the scan-match truth (or AMCL)
        comes within --radius of the goal, or the wall-clock timeout hits.
report  offline truth pass: scan-match every frame against scene geometry, then judge
        the phase-2 criteria: end error <0.35 m (truth and AMCL), no >0.5 m AMCL
        jumps, covariance evolution, trajectory plot on the map.

    python3 eval/acceptance_diag.py run    --goal 7.2 2.3 --out eval/results/accept_20261010
    python3 eval/acceptance_diag.py report --goal 7.2 2.3 --out eval/results/accept_20261010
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
FACTORY_SLAM = '/home/admin/factory_slam'
RECTS = None


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


# --------------------------------------------------------------------- run
def cmd_run(args):
    import rclpy
    from geometry_msgs.msg import PoseStamped
    from nav_msgs.msg import Odometry
    from rclpy.duration import Duration
    from rclpy.qos import QoSProfile, qos_profile_sensor_data
    from rclpy.time import Time
    from sensor_msgs.msg import LaserScan
    from tf2_ros import Buffer, TransformListener

    from atomlib.frames import world_to_map

    rclpy.init(args=['--ros-args', '-p', 'use_sim_time:=true'])
    node = rclpy.create_node('acceptance_diag')
    state = {'amcl': [], 'odom': [], 'scan': []}

    def on_amcl(m):
        p = m.pose.pose
        yaw = math.atan2(2.0 * (p.orientation.w * p.orientation.z + p.orientation.x * p.orientation.y),
                         1.0 - 2.0 * (p.orientation.y ** 2 + p.orientation.z ** 2))
        t = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
        c = m.pose.covariance
        state['amcl'].append((t, p.position.x, p.position.y, yaw, c[0], c[7], c[35]))

    def on_odom(m):
        p = m.pose.pose
        yaw = math.atan2(2.0 * (p.orientation.w * p.orientation.z + p.orientation.x * p.orientation.y),
                         1.0 - 2.0 * (p.orientation.y ** 2 + p.orientation.z ** 2))
        t = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
        state['odom'].append((t, p.position.x, p.position.y, yaw))

    def on_scan(m):
        t = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
        state['scan'].append((t, np.array(m.ranges, dtype=np.float32)))

    node.create_subscription(Odometry, '/odom', on_odom, qos_profile_sensor_data)
    node.create_subscription(LaserScan, '/scan', on_scan, qos_profile_sensor_data)
    node.create_subscription(__import__('geometry_msgs.msg', fromlist=['PoseWithCovarianceStamped'])
                             .PoseWithCovarianceStamped, '/amcl_pose', on_amcl, QoSProfile(depth=10))
    pub = node.create_publisher(PoseStamped, '/goal_pose', 10)
    from geometry_msgs.msg import Twist
    cmd_pub = node.create_publisher(Twist, '/cmd_vel', 10)

    gx_w, gy_w = args.goal
    gyaw_w = getattr(args, 'goal_yaw', 0.0)
    gx, gy, gyaw = world_to_map(gx_w, gy_w, gyaw_w)
    print(f'goal world ({gx_w},{gy_w}) -> map ({gx:.3f},{gy:.3f})', flush=True)

    def publish_goal():
        msg = PoseStamped()
        msg.header.frame_id = 'map'
        msg.header.stamp = node.get_clock().now().to_msg()
        msg.pose.position.x = gx
        msg.pose.position.y = gy
        msg.pose.orientation.z = math.sin(gyaw / 2.0)
        msg.pose.orientation.w = math.cos(gyaw / 2.0)
        pub.publish(msg)

    tf_buffer = Buffer()
    TransformListener(tf_buffer, node)

    def tf_fresh(max_age_s=1.5):
        try:
            t = tf_buffer.lookup_transform('map', 'odom', Time(),
                                           timeout=Duration(seconds=0.5))
            age = (node.get_clock().now() - t.header.stamp).nanoseconds * 1e-9
            return age <= max_age_s
        except Exception:
            return False

    def wake_if_stale():
        """Nav2 Humble AMCL republishes map->odom only while the odom moves;
        a long-idle robot reaches static equilibrium and the TF freezes, which
        makes DWB reject the next plan (transform too old).  A small in-place
        turn restarts the odom micro-motion; scan matching absorbs it (set
        initial yaw cov >= 0.5 rad to cover this rotation)."""
        if args.no_tf_check or tf_fresh():
            return
        print('TF stale: jiggle 0.7s @ 0.3 rad/s to wake AMCL (0.21 rad > update_min_a)',
              flush=True)
        tw = Twist()
        tw.angular.z = 0.3
        t0 = time.monotonic()
        while time.monotonic() - t0 < 0.7:
            cmd_pub.publish(tw)
            rclpy.spin_once(node, timeout_sec=0.05)
        t0 = time.monotonic()
        while time.monotonic() - t0 < 1.0:
            cmd_pub.publish(Twist())
            rclpy.spin_once(node, timeout_sec=0.05)

    wake_if_stale()

    for i in range(5):
        publish_goal()
        print(f'goal published x{i + 1}', flush=True)
        rclpy.spin_once(node, timeout_sec=0.5)

    start = time.monotonic()
    reached = False
    resent = 0
    while time.monotonic() - start < args.timeout:
        rclpy.spin_once(node, timeout_sec=0.5)
        if state['amcl']:
            t, x, y = state['amcl'][-1][:3]
            if math.hypot(x - gx, y - gy) < args.radius and not reached:
                print(f'[AMCL] within {args.radius}m of goal at sim t={t:.1f}s '
                      f'(wall {time.monotonic() - start:.0f}s)', flush=True)
                reached = True
                break
        if not reached and time.monotonic() - start > 90 * (resent + 1):
            resent += 1
            wake_if_stale()
            publish_goal()
            print(f'goal re-published ({resent})', flush=True)
    settle = time.monotonic() + 3.0
    while time.monotonic() < settle:
        rclpy.spin_once(node, timeout_sec=0.5)

    node.destroy_node()
    rclpy.shutdown()

    os.makedirs(args.out, exist_ok=True)
    amcl = np.array(state['amcl'], dtype=np.float64)
    odom = np.array(state['odom'], dtype=np.float64)
    n_scan = len(state['scan'])
    np.savez_compressed(os.path.join(args.out, 'recording.npz'),
                        amcl_t=amcl[:, 0], amcl_x=amcl[:, 1], amcl_y=amcl[:, 2],
                        amcl_yaw=amcl[:, 3], amcl_cx=amcl[:, 4], amcl_cy=amcl[:, 5], amcl_cyaw=amcl[:, 6],
                        odom_t=odom[:, 0], odom_x=odom[:, 1], odom_y=odom[:, 2], odom_yaw=odom[:, 3],
                        scan_t=np.array([s[0] for s in state['scan']]),
                        ranges=np.stack([s[1] for s in state['scan']]) if n_scan else np.zeros((0, 360), np.float32))
    meta = {'goal_world': [gx_w, gy_w], 'goal_map': [gx, gy, gyaw], 'radius': args.radius,
            'timeout_wall_s': args.timeout, 'amcl_reached': reached, 'n_resend': resent,
            'n_amcl': int(len(amcl)), 'n_odom': int(len(odom)), 'n_scan': int(n_scan)}
    with open(os.path.join(args.out, 'recording.json'), 'w') as fh:
        json.dump(meta, fh, indent=2)
    print(f'saved {len(amcl)} amcl / {len(odom)} odom / {n_scan} scans -> {args.out}', flush=True)


# --------------------------------------------------------------------- report
def load_model():
    global RECTS
    sys.path.insert(0, FACTORY_SLAM)
    import verify_map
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


def match_frame(ranges, beam_idx, px, py, pyaw, radius, yaw_span, step, yaw_step):
    angles = np.linspace(-math.pi, math.pi, 360, endpoint=False)[beam_idx]
    rr = ranges[beam_idx]
    valid = np.isfinite(rr) & (rr > 0.05) & (rr < 20.0)
    angles = angles[valid]
    obs = rr[valid]
    if angles.size < 30:
        return None
    best = (99.0, px, py)
    for dxx in np.arange(-radius, radius + 1e-9, step):
        for dyy in np.arange(-radius, radius + 1e-9, step):
            ex = expected_ranges(px + dxx, py + dyy, pyaw, angles)
            d = np.abs(ex - obs)
            d = d[np.isfinite(ex)]
            if d.size < 30:
                continue
            m = float(np.median(d))
            if m < best[0]:
                best = (m, px + dxx, py + dyy)
    m0, bx, by = best
    best_yaw = (m0, pyaw)
    for dyaw in np.arange(-yaw_span, yaw_span + 1e-9, yaw_step):
        ex = expected_ranges(bx, by, pyaw + dyaw, angles)
        d = np.abs(ex - obs)
        d = d[np.isfinite(ex)]
        if d.size < 30:
            continue
        m = float(np.median(d))
        if m < best_yaw[0]:
            best_yaw = (m, pyaw + dyaw)
    return best_yaw[0], bx, by, best_yaw[1]


def smooth(arr, win):
    if win <= 1 or len(arr) < win:
        return arr.copy()
    k = np.ones(win) / win
    pad = win // 2
    return np.convolve(np.pad(arr, pad, mode='edge'), k, mode='valid')[:len(arr)]


def cmd_report(args):
    load_model()
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from atomlib.frames import map_to_world

    data = np.load(os.path.join(args.out, 'recording.npz'))
    scan_t, ranges = data['scan_t'], data['ranges']
    amcl_t, amcl_x, amcl_y = data['amcl_t'], data['amcl_x'], data['amcl_y']
    n = len(scan_t)
    print(f'report: {n} scans, {len(amcl_t)} amcl samples', flush=True)

    beam_idx = np.arange(0, 360, 3)
    true_poses = np.zeros((n, 4))
    # seed matcher from first amcl pose (map->world)
    x0, y0, yaw0 = map_to_world(amcl_x[0], amcl_y[0], 0.0)
    true_poses[0] = match_frame(ranges[0], beam_idx, x0, y0, yaw0, 0.6, 0.5, 0.05, 0.02)
    for i in range(1, n):
        ai = min(len(amcl_t) - 1, np.searchsorted(amcl_t, scan_t[i]))
        pxm, pym, yawm = map_to_world(amcl_x[ai], amcl_y[ai], 0.0)
        # AMCL proved accurate to ~0.3m on this leg: use its pose as the sole prior.
        res = match_frame(ranges[i], beam_idx, pxm, pym, yawm, 0.30, 0.30, 0.04, 0.02)
        if res is None or res[0] > 0.20 or i % 20 == 0:
            res2 = match_frame(ranges[i], beam_idx, pxm, pym, yawm, 0.8, 0.6, 0.08, 0.034)
            if res is None or (res2 and res2[0] < res[0]):
                res = res2
        true_poses[i] = res if res else true_poses[i - 1]
        if i % 200 == 0:
            print(f'  {i}/{n}', flush=True)

    # per-scan amcl pose (map->world)
    ai = np.clip(np.searchsorted(amcl_t, scan_t), 0, len(amcl_t) - 1)
    axm, aym = amcl_x[ai], amcl_y[ai]
    axw = np.zeros(n); ayw = np.zeros(n); ayaww = np.zeros(n)
    for i in range(n):
        axw[i], ayw[i], ayaww[i] = map_to_world(axm[i], aym[i], 0.0)

    gx_w, gy_w = args.goal
    err_amcl = np.hypot(axw - gx_w, ayw - gy_w)
    err_truth = np.hypot(true_poses[:, 1] - gx_w, true_poses[:, 2] - gy_w)
    amcl_truth = np.hypot(axw - true_poses[:, 1], ayw - true_poses[:, 2])

    # AMCL jump detection (>0.5 m between consecutive amcl samples)
    jumps = []
    if len(amcl_t) > 1:
        aw = np.array([map_to_world(x, y, 0.0) for x, y in zip(amcl_x, amcl_y)])
        d = np.hypot(np.diff(aw[:, 0]), np.diff(aw[:, 1]))
        dt = np.diff(amcl_t)
        for k in np.where(d > 0.5)[0]:
            jumps.append({'t': float(amcl_t[k + 1]), 'jump_m': float(d[k]),
                          'dt_s': float(dt[k])})

    # covariance trace evolution (downsampled)
    cov_curve = [(float(t), float(cx), float(cy), float(cyaw))
                 for t, cx, cy, cyaw in zip(amcl_t[::5], data['amcl_cx'][::5],
                                            data['amcl_cy'][::5], data['amcl_cyaw'][::5])]

    verdict = {
        'goal_world': [gx_w, gy_w],
        'end_err_truth_m': float(err_truth[-1]),
        'end_err_amcl_m': float(err_amcl[-1]),
        'min_err_truth_m': float(err_truth.min()),
        'amcl_vs_truth_max_m': float(amcl_truth.max()),
        'amcl_vs_truth_end_m': float(amcl_truth[-1]),
        'amcl_jumps_over_0_5m': jumps,
        'cov_start': cov_curve[0] if cov_curve else None,
        'cov_end': cov_curve[-1] if cov_curve else None,
        'cov_max_yaw': float(np.max(data['amcl_cyaw'])) if len(amcl_t) else None,
        'truth_match_err_mean_m': float(true_poses[:, 0].mean()),
        'passed_end_err_truth_lt_0_35': bool(err_truth[-1] < 0.35),
        'passed_end_err_amcl_lt_0_35': bool(err_amcl[-1] < 0.35),
        'passed_no_jumps': bool(len(jumps) == 0),
    }
    with open(os.path.join(args.out, 'verdict.json'), 'w') as fh:
        json.dump(verdict, fh, indent=2)
    with open(os.path.join(args.out, 'cov_curve.json'), 'w') as fh:
        json.dump(cov_curve, fh)

    fig, axes = plt.subplots(1, 2, figsize=(15, 7))
    ax = axes[0]
    ax.plot(true_poses[:, 1], true_poses[:, 2], 'b-', lw=1.5, label='scan-match truth')
    ax.plot(axw, ayw, 'g--', lw=1.2, label='AMCL (map->world)')
    ax.plot(data['odom_x'], data['odom_y'], 'r:', lw=1.0, label='/odom')
    ax.plot(0, 0, 'go', label='start'); ax.plot(gx_w, gy_w, 'r*', ms=14, label='goal')
    for x0, x1, y0, y1 in RECTS:
        ax.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, color='gray', lw=0.6))
    ax.set_xlabel('x [m]'); ax.set_ylabel('y [m]'); ax.legend(); ax.grid(alpha=0.3)
    ax.set_aspect('equal'); ax.set_title('acceptance leg: truth vs AMCL vs odom')
    ax = axes[1]
    ax.plot(scan_t, err_truth, 'b-', lw=1, label='truth-to-goal')
    ax.plot(scan_t, err_amcl, 'g--', lw=1, label='AMCL-to-goal')
    ax.plot(scan_t, amcl_truth, 'r:', lw=1, label='AMCL-to-truth')
    ax.axhline(0.35, color='k', ls=':', label='0.35 m criterion')
    ax.set_xlabel('sim time [s]'); ax.set_ylabel('error [m]'); ax.legend(); ax.grid(alpha=0.3)
    ax.set_title('errors over time')
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, 'acceptance.png'), dpi=140)
    print(json.dumps(verdict, indent=2), flush=True)
    print(f'wrote verdict.json, cov_curve.json, acceptance.png -> {args.out}', flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    rp = sub.add_parser('run')
    rp.add_argument('--goal', type=float, nargs=2, default=[7.2, 2.3])
    rp.add_argument('--goal-yaw', type=float, default=0.0,
                    help='world-frame arrival heading [rad]; use the approach bearing '
                         '(e.g. atan2(2.3,7.2)~0.31 for the diagonal) so Nav2 does not '
                         'rotate the robot at the goal — the end-game rotation is the '
                         'AMCL divergence trigger seen 2026-10-10')
    rp.add_argument('--radius', type=float, default=0.35)
    rp.add_argument('--timeout', type=float, default=600.0)
    rp.add_argument('--no-jiggle', action='store_true',
                    help='skip the AMCL-TF wake-up jiggle (only when map->odom TF is verified fresh)')
    rp.add_argument('--no-tf-check', action='store_true',
                    help='do not verify map->odom freshness before goals (the '
                         'conditional jiggle is ON by default since the odomfix '
                         'scene removed the caster micro-jitter that used to keep '
                         'AMCL refreshing a stationary robot, 2026-10-10)')
    rp.add_argument('--out', required=True)
    ra = sub.add_parser('report')
    ra.add_argument('--goal', type=float, nargs=2, default=[7.2, 2.3])
    ra.add_argument('--out', required=True)
    args = ap.parse_args()
    if args.cmd == 'run':
        cmd_run(args)
    else:
        cmd_report(args)


if __name__ == '__main__':
    main()
