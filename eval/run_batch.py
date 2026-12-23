# -*- coding: utf-8 -*-
"""Batch driver for the three-way comparison (cloud, runs as admin, overnight-safe).

Groups episodes by obstacle_seed so Isaac restarts only once per scene variant
(3 restarts for the default set), re-initialises AMCL after every restart, runs
every (episode, method) pair through eval/run_episode.py, and resumes cleanly:
an existing <episode>/<method>.json marks the leg as done.

    python3 eval/run_batch.py --methods nav2 hybrid e2e
    python3 eval/run_batch.py --only diag_lr_ur --methods nav2 --video

Use eval/run_batch.sh so the ROS environment is sourced first.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

import yaml

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(REPO, 'eval', 'results')

SCENES = {
    'none': '/home/admin/factory_slam/factory_slam_1.usd',
}
NAV_MAPS = {
    'none': os.path.join(REPO, 'factory_slam', 'maps', 'factory_map_nav.yaml'),
}


def sh(cmd, timeout=120, env_extra=None, log=None):
    fh = open(log, 'ab') if log else subprocess.DEVNULL
    env = dict(os.environ)
    env.update(env_extra or {})
    proc = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT, env=env)
    try:
        return proc.wait(timeout=timeout)
    finally:
        if log:
            fh.close()


def spawn_logged(cmd, log, env_extra=None):
    os.makedirs(os.path.dirname(log), exist_ok=True)
    fh = open(log, 'ab')
    env = dict(os.environ)
    env.update(env_extra or {})
    return subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT, env=env,
                            start_new_session=True)


def scene_for(seed):
    if str(seed) == 'none':
        return SCENES['none']
    return os.path.join(REPO, 'scenes', 'variants', f'factory_nav_seed{seed}.usd')


def nav_map_for(seed):
    if str(seed) == 'none':
        return NAV_MAPS['none']
    return os.path.join(REPO, 'factory_slam', 'maps', f'factory_map_nav_seed{seed}.yaml')


def restart_isaac(scene, log):
    print(f'[batch] restarting Isaac with {scene}', flush=True)
    sh(['bash', '/home/admin/factory_slam/stop_all.sh'], timeout=120)
    time.sleep(5)
    spawn_logged(['bash', '/home/admin/factory_slam/start_isaac.sh'], log,
                 env_extra={'FACTORY_SLAM_SCENE': scene})
    code = sh([sys.executable, '/home/admin/factory_slam/wait_ready.py', 'scan'],
              timeout=300)
    if code != 0:
        raise RuntimeError('Isaac did not come up (scan wait timed out)')


def start_nav(nav_map, log):
    sh(['bash', os.path.join(REPO, 'nav2_factory', 'stop_nav.sh'), 'nav'], timeout=60)
    time.sleep(2)
    spawn_logged(['bash', os.path.join(REPO, 'nav2_factory', 'start_nav.sh')], log,
                 env_extra={'NAV_MAP': nav_map, 'NAV_REPO': REPO})


def result_exists(episode, method):
    path = os.path.join(RESULTS, episode, f'{method}.json')
    if not os.path.exists(path):
        return False
    try:
        return 'success' in json.load(open(path))
    except (OSError, ValueError):
        return False


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--methods', nargs='+', default=['nav2', 'hybrid', 'e2e'],
                    choices=['nav2', 'hybrid', 'e2e'])
    ap.add_argument('--only', nargs='+', default=None, help='episode names subset')
    ap.add_argument('--video', action='store_true',
                    help='record desktop video for every leg')
    ap.add_argument('--results', default=RESULTS)
    args = ap.parse_args()

    eps = yaml.safe_load(open(os.path.join(REPO, 'eval', 'episodes.yaml'),
                              encoding='utf-8'))
    episodes = eps['episodes']
    if args.only:
        episodes = [e for e in episodes if e['name'] in args.only]
    groups = {}
    for e in episodes:
        groups.setdefault(str(e.get('obstacle_seed', 'none')), []).append(e)

    os.makedirs(args.results, exist_ok=True)
    failures = []
    for seed, items in groups.items():
        scene = scene_for(seed)
        nav_map = nav_map_for(seed)
        if not os.path.exists(scene):
            raise RuntimeError(f'variant scene missing: {scene} '
                               '(run eval/bake_variants.py first)')
        if not os.path.exists(nav_map):
            raise RuntimeError(f'variant nav map missing: {nav_map} '
                               '(run eval/bake_variants.py first)')
        batch_log = os.path.join(args.results, 'logs')
        restart_isaac(scene, os.path.join(batch_log, f'isaac_seed_{seed}.log'))
        start_nav(nav_map, os.path.join(batch_log, f'nav_seed_{seed}.log'))

        first_leg = True
        for ep in items:
            for method in args.methods:
                if result_exists(ep['name'], method):
                    print(f'[batch] skip {ep["name"]}/{method} (result exists)',
                          flush=True)
                    continue
                cmd = [sys.executable, os.path.join(REPO, 'eval', 'run_episode.py'),
                       '--episode', ep['name'], '--method', method,
                       '--results', args.results]
                if first_leg:
                    cmd.append('--init-spawn')
                if args.video:
                    cmd.append('--video')
                print(f'[batch] === {ep["name"]} / {method} ===', flush=True)
                code = subprocess.run(cmd).returncode
                first_leg = False
                if code != 0:
                    failures.append((ep['name'], method, code))
                    print(f'[batch] FAILED {ep["name"]}/{method} (exit {code})',
                          flush=True)

    sh(['bash', os.path.join(REPO, 'nav2_factory', 'stop_nav.sh')], timeout=60)
    sh(['bash', '/home/admin/factory_slam/stop_all.sh'], timeout=120)
    print(f'[batch] done. failures: {failures}', flush=True)
    return 1 if failures else 0


if __name__ == '__main__':
    raise SystemExit(main())
