#!/usr/bin/env python3
"""Odom drift quantification for the factory scene (phase 1, 2026-10-10).

Drive a straight line by /cmd_vel, cut off by *odometer distance* (never wall
clock — sim runs ~0.33x), record /odom poses and every /scan frame, then recover
the true pose per frame by matching scans against the known scene geometry
(the same wall/rack/obstacle rectangles used by factory_slam/fit_pose.py,
validated to 293/360 inliers at 8 cm median).

Usage:
  python3 eval/odom_drift_experiment.py run    --speed 0.2 --distance 2.0 --out <dir>
  python3 eval/odom_drift_experiment.py analyze --out <dir>   # scan-match, writes drift_series.csv
  python3 eval/odom_drift_experiment.py report  --out <dir>   # metrics+plots from drift_series.csv
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

import numpy as np

FACTORY_SLAM = '/home/admin/factory_slam'
RECTS = None  # lazy: model rects from verify_map, loaded in analyze


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


# ---------------------------------------------------------------- run phase
def cmd_run(args):
    import rclpy
    from geometry_msgs.msg import Twist
    from nav_msgs.msg import Odometry
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import LaserScan

    rclpy.init(args=['--ros-args', '-p', 'use_sim_time:=true'])
    node = rclpy.create_node('odom_drift_run')
    state = {'odom': [], 'scan': []}

    def on_odom(msg):
        p = msg.pose.pose
        yaw = math.atan2(2.0 * (p.orientation.w * p.orientation.z + p.orientation.x * p.orientation.y),
                         1.0 - 2.0 * (p.orientation.y ** 2 + p.orientation.z ** 2))
        t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        state['odom'].append((t, p.position.x, p.position.y, yaw))

    def on_scan(msg):
        t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        state['scan'].append((t, np.array(msg.ranges, dtype=np.float32)))

    node.create_subscription(Odometry, '/odom', on_odom, qos_profile_sensor_data)
    node.create_subscription(LaserScan, '/scan', on_scan, qos_profile_sensor_data)
    pub = node.create_publisher(Twist, '/cmd_vel', 10)

    def drive(speed, distance, tag):
        print(f'[run:{tag}] driving speed={speed} until odom distance>={distance}', flush=True)
        travelled = 0.0
        last = None
        twist = Twist()
        twist.linear.x = speed
        while travelled < distance:
            rclpy.spin_once(node, timeout_sec=0.05)
            if state['odom']:
                cur = state['odom'][-1]
                if last is not None:
                    travelled += math.hypot(cur[1] - last[1], cur[2] - last[2])
                last = cur
            pub.publish(twist)
        for _ in range(20):
            pub.publish(Twist())
            rclpy.spin_once(node, timeout_sec=0.05)
        print(f'[run:{tag}] odom distance={travelled:.3f}', flush=True)

    drive(args.speed, args.distance, f'{args.speed}mps')
    if args.speed2 > 0:
        drive(args.speed2, args.distance2, f'{args.speed2}mps')

    node.destroy_node()
    rclpy.shutdown()

    os.makedirs(args.out, exist_ok=True)
    odom = np.array(state['odom'], dtype=np.float64)
    n_scan = len(state['scan'])
    t_scan = np.array([s[0] for s in state['scan']], dtype=np.float64)
    ranges = np.stack([s[1] for s in state['scan']]) if n_scan else np.zeros((0, 360), np.float32)
    np.savez_compressed(os.path.join(args.out, 'recording.npz'),
                        odom_t=odom[:, 0], odom_x=odom[:, 1], odom_y=odom[:, 2], odom_yaw=odom[:, 3],
                        scan_t=t_scan, ranges=ranges)
    meta = {'speed': args.speed, 'distance': args.distance,
            'speed2': args.speed2, 'distance2': args.distance2,
            'n_odom': int(len(odom)), 'n_scan': int(n_scan),
            'cutoff': 'odometer_distance'}
    with open(os.path.join(args.out, 'recording.json'), 'w') as fh:
        json.dump(meta, fh, indent=2)
    print(f'saved {len(odom)} odom samples, {n_scan} scans -> {args.out}', flush=True)


# ---------------------------------------------------------------- analyze phase
def load_model():
    global RECTS
    sys.path.insert(0, FACTORY_SLAM)
    import verify_map  # read-only import of the handover geometry
    RECTS = np.array(list({**verify_map.WALLS, **verify_map.RACKS, **verify_map.OBSTACLE}.values()),
                     dtype=float)


def expected_ranges(x, y, yaw, angles):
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


def match_frame(ranges, beam_idx, px, py, pyaw, radius, yaw_span, step, yaw_step):
    """Grid search best (median beam error) near a prior pose."""
    angles = np.linspace(-math.pi, math.pi, 360, endpoint=False)[beam_idx]
    valid = np.isfinite(ranges[beam_idx]) & (ranges[beam_idx] > 0.05) & (ranges[beam_idx] < 20.0)
    angles = angles[valid]
    obs = ranges[beam_idx][valid]
    if angles.size < 30:
        return None
    best = (99.0, px, py)
    for dxx in np.arange(-radius, radius + 1e-9, step):
        for dyy in np.arange(-radius, radius + 1e-9, step):
            ex = expected_ranges(px + dxx, py + dyy, pyaw, angles)
            diff = np.abs(ex - obs)
            diff = diff[np.isfinite(ex)]
            if diff.size < 30:
                continue
            m = float(np.median(diff))
            if m < best[0]:
                best = (m, px + dxx, py + dyy)
    m0, bx, by = best
    best_yaw = (m0, pyaw)
    for dyaw in np.arange(-yaw_span, yaw_span + 1e-9, yaw_step):
        ex = expected_ranges(bx, by, pyaw + dyaw, angles)
        diff = np.abs(ex - obs)
        diff = diff[np.isfinite(ex)]
        if diff.size < 30:
            continue
        m = float(np.median(diff))
        if m < best_yaw[0]:
            best_yaw = (m, pyaw + dyaw)
    return best_yaw[0], bx, by, best_yaw[1]


def cmd_analyze(args):
    load_model()
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    data = np.load(os.path.join(args.out, 'recording.npz'))
    odom_t, odom_x, odom_y, odom_yaw = data['odom_t'], data['odom_x'], data['odom_y'], data['odom_yaw']
    scan_t, ranges = data['scan_t'], data['ranges']
    n = len(scan_t)
    print(f'analyzing {n} scan frames...', flush=True)

    beam_idx = np.arange(0, 360, 3)  # 120 beams: 3x faster, still dense
    true_poses = np.zeros((n, 4))    # match_err, x, y, yaw
    true_poses[0] = match_frame(ranges[0], beam_idx, 0.0, 0.0, 0.0, 0.5, 0.30, 0.05, 0.02)
    coarse_every = max(1, int(args.coarse_every))
    for i in range(1, n):
        j = max(0, np.searchsorted(odom_t, scan_t[i - 1]) - 1)
        k = min(len(odom_t) - 1, np.searchsorted(odom_t, scan_t[i]))
        if k <= j:
            k = min(len(odom_t) - 1, j + 1)
        dxo = odom_x[k] - odom_x[j]
        dyo = odom_y[k] - odom_y[j]
        _, pxe, pye, yawe = true_poses[i - 1]
        res = match_frame(ranges[i], beam_idx, pxe + dxo, pye + dyo, yawe, 0.15, 0.10, 0.03, 0.017)
        if res is None or res[0] > args.reacquire or i % coarse_every == 0:
            res2 = match_frame(ranges[i], beam_idx, pxe + dxo, pye + dyo, yawe,
                               args.coarse_radius, 0.60, 0.08, 0.034)
            if res is None or (res2 and res2[0] < res[0]):
                res = res2
        if res is None:
            true_poses[i] = true_poses[i - 1]
            continue
        if res[0] > 0.25:
            print(f'  frame {i}: weak match err={res[0]:.2f} pose=({res[1]:.2f},{res[2]:.2f})', flush=True)
        true_poses[i] = res
        if i % 100 == 0:
            print(f'  {i}/{n}', flush=True)

    oi = np.clip(np.searchsorted(odom_t, scan_t), 0, len(odom_t) - 1)
    ox, oy, oyaw = odom_x[oi], odom_y[oi], odom_yaw[oi]

    # distance axis: odom path length (smooth, complete); matched-pose frame
    # increments are match-noise dominated and must not be integrated
    odo_seg = np.hypot(np.diff(ox), np.diff(oy))
    dist = np.concatenate([[0.0], np.cumsum(odo_seg)])
    ex = ox - true_poses[:, 1]
    ey = oy - true_poses[:, 2]
    err = np.hypot(ex, ey)
    along = ex * np.cos(true_poses[:, 3]) + ey * np.sin(true_poses[:, 3])
    lat = -ex * np.sin(true_poses[:, 3]) + ey * np.cos(true_poses[:, 3])
    yaw_err = np.array([wrap(a - b) for a, b in zip(oyaw, true_poses[:, 3])])

    out_csv = os.path.join(args.out, 'drift_series.csv')
    with open(out_csv, 'w') as fh:
        fh.write('t_scan,dist_odom,odom_x,odom_y,odom_yaw,true_x,true_y,true_yaw,'
                 'err_m,along_m,lat_m,yaw_err_rad,match_err_m\n')
        for i in range(n):
            fh.write(f'{scan_t[i]:.3f},{dist[i]:.3f},{ox[i]:.4f},{oy[i]:.4f},{oyaw[i]:.4f},'
                     f'{true_poses[i,1]:.4f},{true_poses[i,2]:.4f},{true_poses[i,3]:.4f},'
                     f'{err[i]:.4f},{along[i]:.4f},{lat[i]:.4f},{yaw_err[i]:.4f},'
                     f'{true_poses[i,0]:.4f}\n')

    summary = build_summary(dist, err, yaw_err, lat, along, true_poses)
    with open(os.path.join(args.out, 'drift_summary.json'), 'w') as fh:
        json.dump(summary, fh, indent=2)

    fig, axes = plt.subplots(2, 2, figsize=(13, 10))
    ax = axes[0, 0]
    ax.plot(true_poses[:, 1], true_poses[:, 2], 'b-', label='scan-match truth', lw=1.5)
    ax.plot(ox, oy, 'r--', label='/odom', lw=1.2)
    ax.plot(true_poses[0, 1], true_poses[0, 2], 'go', label='start')
    ax.plot(true_poses[-1, 1], true_poses[-1, 2], 'ks', label='end (truth)')
    ax.plot(ox[-1], oy[-1], 'rs', label='end (odom)')
    for x0, x1, y0, y1 in RECTS:
        ax.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, color='gray', lw=0.6))
    ax.set_xlabel('x [m]'); ax.set_ylabel('y [m]'); ax.legend(); ax.set_title('trajectory: odom vs truth')
    ax.set_aspect('equal'); ax.grid(alpha=0.3)
    ax = axes[0, 1]
    ax.plot(dist, err, lw=1)
    for name, s in summary.items():
        ax.plot(dist, s['drift_m_per_m'] * dist + s['drift_intercept_m'], '--',
                label=f"{name} fit {s['drift_m_per_m']:.3f} m/m")
    ax.set_xlabel('true distance [m]'); ax.set_ylabel('|odom-truth| [m]')
    ax.legend(); ax.grid(alpha=0.3); ax.set_title('position drift vs distance')
    ax = axes[1, 0]
    ax.plot(dist, lat, label='lateral', lw=1)
    ax.plot(dist, along, label='along-track', lw=1)
    ax.set_xlabel('true distance [m]'); ax.set_ylabel('error [m]')
    ax.legend(); ax.grid(alpha=0.3); ax.set_title('error decomposition')
    ax = axes[1, 1]
    ax.plot(dist, np.degrees(yaw_err), lw=1)
    ax.set_xlabel('true distance [m]'); ax.set_ylabel('yaw err [deg]')
    ax.grid(alpha=0.3); ax.set_title('heading drift')
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, 'drift_analysis.png'), dpi=140)
    print(json.dumps(summary, indent=2), flush=True)
    print(f'wrote {out_csv}, drift_summary.json, drift_analysis.png -> {args.out}', flush=True)


def build_summary(dist, err, yaw_err, lat, along, true_poses):
    """Split runs on the odom-distance plateau between drives (stop segment)."""
    vel = np.gradient(dist)
    plateau = np.where(np.abs(vel) < 1e-5)[0]
    if len(plateau) > 0:
        mid = int(np.median(plateau))
        ranges = [(0, mid), (mid, len(dist))]
    else:
        ranges = [(0, len(dist))]
    summary = {}
    for idx, (a, b) in enumerate(ranges, 1):
        if b - a < 50:
            continue
        d, e = dist[a:b], err[a:b]
        dd = d - d[0]
        mask = dd > 0.1
        if mask.sum() < 10:
            continue
        slope, intercept = np.polyfit(dd[mask], e[mask], 1)
        yw = yaw_err[a:b]
        yslope, yint = np.polyfit(dd[mask], yw[mask], 1)
        summary[f'run{idx}'] = {
            'n_frames': int(mask.sum()),
            'dist_m': float(d[-1] - d[0]),
            'final_err_m': float(e[-1]),
            'max_err_m': float(e.max()),
            'rms_err_m': float(np.sqrt(np.mean(e ** 2))),
            'drift_m_per_m': float(slope),
            'drift_intercept_m': float(intercept),
            'final_yaw_err_rad': float(yw[-1]),
            'yaw_drift_rad_per_m': float(yslope),
            'lateral_final_m': float(lat[a:b][-1]),
            'along_final_m': float(along[a:b][-1]),
            'mean_match_err_m': float(true_poses[a:b, 0].mean()),
        }
    return summary


def smooth(arr, win):
    """Centered moving average (physics contact jitter is ~3 mm/frame; drift is 0.1-1 m)."""
    if win <= 1 or len(arr) < win:
        return arr.copy()
    k = np.ones(win) / win
    pad = win // 2
    ap = np.pad(arr, pad, mode='edge')
    return np.convolve(ap, k, mode='valid')[:len(arr)]


def cmd_report(args):
    load_model()
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    d = np.genfromtxt(os.path.join(args.out, 'drift_series.csv'), delimiter=',', names=True)
    dist_col = 'dist_odom' if 'dist_odom' in d.dtype.names else 'dist_true'
    n = len(d)
    W = 15
    sx = smooth(d['true_x'], W); sy = smooth(d['true_y'], W); syaw_t = smooth(d['true_yaw'], W)
    ox_s = smooth(d['odom_x'], W); oy_s = smooth(d['odom_y'], W); oyaw_s = smooth(d['odom_yaw'], W)
    dist = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(ox_s), np.diff(oy_s)))])
    ex = ox_s - sx; ey = oy_s - sy
    err = np.hypot(ex, ey)
    along = ex * np.cos(syaw_t) + ey * np.sin(syaw_t)
    lat = -ex * np.sin(syaw_t) + ey * np.cos(syaw_t)
    yaw_err = np.array([wrap(a - b) for a, b in zip(oyaw_s, syaw_t)])
    summary = build_summary(dist, err, yaw_err, lat, along,
                            np.column_stack([d['match_err_m']] * 4))
    # attach speeds from recording meta
    meta_path = os.path.join(args.out, 'recording.json')
    if os.path.exists(meta_path):
        with open(meta_path) as fh:
            meta = json.load(fh)
        speeds = [meta['speed'], meta.get('speed2', 0.0)]
        for i, name in enumerate(sorted(summary)):
            if i < len(speeds):
                summary[name]['speed_mps'] = speeds[i]
    with open(os.path.join(args.out, 'drift_summary.json'), 'w') as fh:
        json.dump(summary, fh, indent=2)

    fig, axes = plt.subplots(2, 2, figsize=(13, 10))
    ax = axes[0, 0]
    ax.plot(sx, sy, 'b-', label='scan-match truth', lw=1.5)
    ax.plot(ox_s, oy_s, 'r--', label='/odom', lw=1.2)
    for x0, x1, y0, y1 in RECTS:
        ax.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, color='gray', lw=0.6))
    ax.set_xlabel('x [m]'); ax.set_ylabel('y [m]'); ax.legend(); ax.set_title('trajectory: odom vs truth')
    ax.set_aspect('equal'); ax.grid(alpha=0.3)
    ax = axes[0, 1]
    ax.plot(dist, err, lw=1)
    for name, s in summary.items():
        ax.plot(dist, s['drift_m_per_m'] * dist + s['drift_intercept_m'], '--',
                label=f"{name}@{s.get('speed_mps', '?')}m/s fit {s['drift_m_per_m']:.3f} m/m")
    ax.set_xlabel('odometer distance [m]'); ax.set_ylabel('|odom-truth| [m]')
    ax.legend(); ax.grid(alpha=0.3); ax.set_title('position drift vs distance')
    ax = axes[1, 0]
    ax.plot(dist, lat, label='lateral', lw=1)
    ax.plot(dist, along, label='along-track', lw=1)
    ax.set_xlabel('odometer distance [m]'); ax.set_ylabel('error [m]')
    ax.legend(); ax.grid(alpha=0.3); ax.set_title('error decomposition')
    ax = axes[1, 1]
    ax.plot(dist, np.degrees(yaw_err), lw=1)
    ax.set_xlabel('odometer distance [m]'); ax.set_ylabel('yaw err [deg]')
    ax.grid(alpha=0.3); ax.set_title('heading drift')
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, 'drift_analysis.png'), dpi=140)
    print(json.dumps(summary, indent=2), flush=True)
    print(f'wrote drift_summary.json, drift_analysis.png -> {args.out}', flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    rp = sub.add_parser('run')
    rp.add_argument('--speed', type=float, default=0.2)
    rp.add_argument('--distance', type=float, default=2.0)
    rp.add_argument('--speed2', type=float, default=0.0)
    rp.add_argument('--distance2', type=float, default=2.0)
    rp.add_argument('--out', required=True)
    ra = sub.add_parser('analyze')
    ra.add_argument('--out', required=True)
    ra.add_argument('--coarse-every', type=int, default=25)
    ra.add_argument('--coarse-radius', type=float, default=1.0)
    ra.add_argument('--reacquire', type=float, default=0.20)
    rr = sub.add_parser('report')
    rr.add_argument('--out', required=True)
    args = ap.parse_args()
    if args.cmd == 'run':
        cmd_run(args)
    elif args.cmd == 'analyze':
        cmd_analyze(args)
    else:
        cmd_report(args)


if __name__ == '__main__':
    main()
