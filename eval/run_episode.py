# -*- coding: utf-8 -*-
"""Drive ONE measured leg of the three-way eval on the cloud (runs as admin).

Teleport-free protocol (identical for all three methods):
  1. Nav2 drives the robot from wherever it is to the episode start pose
     (this positioning leg is NOT recorded);
  2. the recorder anchors odom->world at the known start pose and starts the CSV;
  3. the chosen method runs to the goal;
  4. the leg is judged from the CSV (reach/collision/path/time/smoothness).

Requires: Isaac up with the right scene variant, nav2_factory stack running
(run_batch.py arranges both).  Source the ROS env first, or use eval/run_batch.sh.

    python3 eval/run_episode.py --episode diag_lr_ur --method nav2 --video
"""
from __future__ import annotations

import argparse
import json
import math
import os
import signal
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import yaml

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOCK_DIR = os.environ.get('FACTORY_LOCK_DIR', '/home/admin/.cache/factory_slam')


# ------------------------------------------------------------------ shell helpers
def log_path(results_dir, name):
    return os.path.join(results_dir, 'logs', name)


def spawn(cmd, log, role=None, env_extra=None):
    """Start a background process in its own group; optionally record a pid file."""
    os.makedirs(os.path.dirname(log), exist_ok=True)
    fh = open(log, 'ab')
    env = dict(os.environ)
    env.update(env_extra or {})
    proc = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT, env=env,
                            start_new_session=True)
    if role:
        os.makedirs(LOCK_DIR, exist_ok=True)
        with open(os.path.join(LOCK_DIR, f'{role}.pid'), 'w') as pf:
            with open(f'/proc/{proc.pid}/stat') as sf:
                birth = sf.read().split(') ', 1)[1].split()[19]
            pf.write(f'{proc.pid} {birth}\n')
    return proc


def stop_proc(proc, sig=signal.SIGINT, wait=8.0):
    if proc.poll() is not None:
        return
    try:
        os.killpg(proc.pid, sig)
    except ProcessLookupError:
        return
    try:
        proc.wait(timeout=wait)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.wait(timeout=5)


def run(cmd, timeout, log=None):
    """Foreground run with timeout; returns the exit code (or -1 on timeout)."""
    fh = open(log, 'ab') if log else subprocess.DEVNULL
    proc = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT,
                            start_new_session=True)
    try:
        return proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGINT)
        try:
            proc.wait(timeout=8)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait(timeout=5)
        return -1
    finally:
        if log:
            fh.close()


# ------------------------------------------------------------------ ROS probes
def node_list():
    out = subprocess.run(['ros2', 'node', 'list'], capture_output=True, text=True,
                         timeout=20).stdout
    return out.split()


def wait_nav_stack(timeout=240.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            nodes = node_list()
            if '/bt_navigator' in nodes and '/amcl' in nodes:
                return True
        except Exception:  # noqa: BLE001
            pass
        time.sleep(3)
    return False


def ensure_nav_stack(results_dir):
    if wait_nav_stack(timeout=10):
        return True
    print('[episode] starting the nav2 stack ...', flush=True)
    spawn(['bash', os.path.join(REPO, 'nav2_factory', 'start_nav.sh')],
          log_path(results_dir, 'nav_stack.log'), role='nav')
    return wait_nav_stack()


def read_odom_once(timeout=15.0):
    import rclpy
    from nav_msgs.msg import Odometry
    from rclpy.qos import qos_profile_sensor_data
    rclpy.init()
    node = rclpy.create_node('episode_odom_probe')
    got = {}

    def on_msg(msg):
        q = msg.pose.pose.orientation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y),
                         1 - 2 * (q.y * q.y + q.z * q.z))
        got['pose'] = (msg.pose.pose.position.x, msg.pose.pose.position.y, yaw)

    node.create_subscription(Odometry, '/odom', on_msg, qos_profile_sensor_data)
    deadline = time.monotonic() + timeout
    while 'pose' not in got and time.monotonic() < deadline:
        rclpy.spin_once(node, timeout_sec=0.2)
    node.destroy_node()
    rclpy.shutdown()
    if 'pose' not in got:
        raise RuntimeError('no /odom received')
    return got['pose']


def finish(result, results_dir, code):
    out = os.path.join(results_dir, f'{result["method"]}.json')
    with open(out, 'w') as fh:
        json.dump(result, fh, indent=2)
    print(f'[episode] result: {out}', flush=True)
    return code


# ------------------------------------------------------------------ main flow
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--episode', required=True)
    ap.add_argument('--method', choices=['nav2', 'hybrid', 'e2e'], required=True)
    ap.add_argument('--init-spawn', action='store_true',
                    help='re-initialise AMCL at spawn_world first (after an Isaac restart)')
    ap.add_argument('--video', action='store_true')
    ap.add_argument('--results', default=os.path.join(REPO, 'eval', 'results'))
    args = ap.parse_args()

    eps = yaml.safe_load(open(os.path.join(REPO, 'eval', 'episodes.yaml'),
                              encoding='utf-8'))
    ep = next(e for e in eps['episodes'] if e['name'] == args.episode)
    spawn_world = eps.get('spawn_world', [0.0, 0.0, 0.0])
    goal_tol = float(eps.get('goal_tolerance', 0.25))
    sim_budget = float(eps.get('timeout_sim_seconds', 240))
    wall_budget = sim_budget * 4.0          # sim runs at ~0.33x real time + margin
    sx, sy, syaw = ep['start']
    gx, gy = ep['goal']
    results_dir = os.path.join(args.results, args.episode)
    os.makedirs(results_dir, exist_ok=True)

    result = {'episode': args.episode, 'method': args.method,
              'start': ep['start'], 'goal': ep['goal'],
              'obstacle_seed': ep.get('obstacle_seed'),
              'started_wall': time.strftime('%Y-%m-%d %H:%M:%S')}

    # 1. nav stack up (+ optional AMCL re-init at the scene spawn)
    if not ensure_nav_stack(results_dir):
        result['error'] = 'nav stack did not come up'
        return finish(result, results_dir, 1)
    if args.init_spawn:
        code = run([sys.executable,
                    os.path.join(REPO, 'nav2_factory', 'set_initial_pose.py'),
                    str(spawn_world[0]), str(spawn_world[1]),
                    '--yaw', str(spawn_world[2])], timeout=60,
                   log=log_path(results_dir, 'set_initial_pose.log'))
        if code != 0:
            result['error'] = f'set_initial_pose exit {code}'
            return finish(result, results_dir, 1)

    # 2. positioning leg (not recorded): Nav2 to the episode start
    print(f'[episode] positioning to start ({sx}, {sy}) ...', flush=True)
    code = -1
    for attempt in (1, 2):
        code = run([sys.executable, os.path.join(REPO, 'nav2_factory', 'send_goal.py'),
                    str(sx), str(sy), '--yaw', str(syaw), '--timeout', '420'],
                   timeout=450, log=log_path(results_dir, 'positioning.log'))
        if code == 0:
            break
        print(f'[episode] positioning attempt {attempt} failed (exit {code})',
              flush=True)
    if code != 0:
        result['error'] = 'could not reach the start pose'
        return finish(result, results_dir, 1)

    # 3. recorder + optional video
    csv_path = os.path.join(results_dir, f'{args.method}.csv')
    recorder = spawn([sys.executable, os.path.join(REPO, 'eval', 'record_trajectory.py'),
                      '--out', csv_path, '--anchor-world', str(sx), str(sy), str(syaw)],
                     log_path(results_dir, f'record_{args.method}.log'), role='record')
    time.sleep(2)     # let the recorder subscribe before the robot moves
    video_path = os.path.join(results_dir, f'{args.method}.mp4')
    if args.video:
        run(['bash', os.path.join(REPO, 'eval', 'record_demo.sh'), 'start', video_path],
            timeout=20)

    # 4. the measured leg
    print(f'[episode] measured leg: {args.method} -> ({gx}, {gy})', flush=True)
    leg_code = -1
    leg_proc = None
    try:
        if args.method == 'nav2':
            leg_code = run([sys.executable,
                            os.path.join(REPO, 'nav2_factory', 'send_goal.py'),
                            str(gx), str(gy), '--timeout', str(int(wall_budget))],
                           timeout=wall_budget + 60,
                           log=log_path(results_dir, 'leg_nav2.log'))
        elif args.method == 'hybrid':
            leg_proc = spawn([sys.executable,
                              os.path.join(REPO, 'nav_rl', 'hybrid_planner.py'),
                              '--model', os.path.join(REPO, 'rl2d', 'models',
                                                      'ppo_hybrid.zip'),
                              '--goal-world', str(gx), str(gy),
                              '--max-sim-seconds', str(sim_budget)],
                             log_path(results_dir, 'leg_hybrid.log'), role='hybrid')
            leg_code = leg_proc.wait(timeout=wall_budget)
        else:
            odom_now = read_odom_once()
            # T_wo = start_world * inv(odom_now); goal_odom = inv(T_wo) * goal_world
            from atomlib.se2 import compose as se2_compose, inv as se2_inv
            t_wo = se2_compose((sx, sy, syaw), se2_inv(odom_now))
            gxo, gyo, _ = se2_compose(se2_inv(t_wo), (gx, gy, 0.0))
            print(f'[episode] goal in odom frame: ({gxo:.3f}, {gyo:.3f})', flush=True)
            leg_proc = spawn([sys.executable,
                              os.path.join(REPO, 'nav_rl', 'e2e_planner.py'),
                              '--model', os.path.join(REPO, 'rl2d', 'models',
                                                      'ppo_e2e.zip'),
                              '--goal-odom', f'{gxo:.4f}', f'{gyo:.4f}',
                              '--max-sim-seconds', str(sim_budget)],
                             log_path(results_dir, 'leg_e2e.log'), role='e2e')
            leg_code = leg_proc.wait(timeout=wall_budget)
    except subprocess.TimeoutExpired:
        leg_code = -1
    finally:
        if leg_proc is not None and leg_proc.poll() is None:
            stop_proc(leg_proc)
        if args.video:
            run(['bash', os.path.join(REPO, 'eval', 'record_demo.sh'), 'stop'],
                timeout=30)
        stop_proc(recorder)
    result['leg_exit_code'] = leg_code

    # 5. judge
    from eval.metrics import compute_episode_metrics
    metrics = compute_episode_metrics(csv_path, (gx, gy), goal_tol)
    result['metrics'] = metrics
    result['success'] = bool(metrics.get('reached')) and leg_code == 0
    if args.video:
        result['video'] = video_path
    result['csv'] = csv_path
    print(f'[episode] success={result["success"]} metrics={metrics}', flush=True)
    return finish(result, results_dir, 0 if result['success'] else 1)


if __name__ == '__main__':
    raise SystemExit(main())
