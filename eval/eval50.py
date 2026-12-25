#!/usr/bin/env python3
"""Fixed-seed n=50 eval set with the dynamic obstacle (2026-10-11, plan B/C compare).

Two diagonal directions x 25 episodes each, deterministic obstacle phase via
fixed reset seeds:
  dir A  lower left -> upper right: (0.0,-2.2) -> (7.2, 2.3)
  dir B  upper right -> lower left: (7.2, 2.3) -> (0.0,-2.2)

Metrics per episode: success / collision / path efficiency (travelled / beeline)
/ min clearance (min over steps of min scan range) / steps.  Grouped stats per
direction plus overall, saved as JSON + CSV next to the report.

    python3 eval/eval50.py --model eval/results/train_e2e_dyn_1011.zip --mode e2e \
        --tag e2e_dyn
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

MAP = os.path.join(REPO, 'factory_slam', 'maps', 'factory_map_nav.yaml')
DIR_A = ((0.0, -2.2), (7.2, 2.3))    # lower left -> upper right
DIR_B = ((7.2, 2.3), (0.0, -2.2))    # upper right -> lower left
EP_SEED0 = 20000                     # fixed eval seeds => fixed obstacle phases
N_PER_DIR = 25


def run_one(model, env, start_w, goal_w, seed):
    env.fixed_episode = {'start': (start_w[0], start_w[1], 0.0), 'goal': goal_w}
    obs, _ = env.reset(seed=seed)
    # face the goal at spawn (matches deployment: robot starts aimed roughly at goal)
    env.pose = (env.pose[0], env.pose[1],
                math.atan2(env.goal[1] - env.pose[1], env.goal[0] - env.pose[0]))
    env.est = env.pose
    if env.mode == 'hybrid':
        from rl2d import spawn
        env.path, _ = spawn.global_path(env.fmap, env.pose[:2], env.goal)
    beeline = math.hypot(goal_w[0] - start_w[0], goal_w[1] - start_w[1])
    done = False
    min_clear = math.inf
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, _, term, trunc, info = env.step(action)
        step_min = float(info.get('scan_min', math.inf))
        min_clear = min(min_clear, step_min)
        done = term or trunc
    travelled = env.travelled
    return {
        'success': bool(info['success']),
        'collision': bool(info['collision']),
        'steps': int(info['steps']),
        'travelled_m': round(travelled, 3),
        'beeline_m': round(beeline, 3),
        'efficiency': round(beeline / travelled, 3) if travelled > 1e-6 else 0.0,
        'min_clear_m': round(min_clear, 3) if np.isfinite(min_clear) else -1.0,
    }


def summarise(rows):
    n = len(rows)
    out = {
        'n': n,
        'success_pct': round(100.0 * sum(r['success'] for r in rows) / n, 1),
        'collision_pct': round(100.0 * sum(r['collision'] for r in rows) / n, 1),
        'mean_steps': round(float(np.mean([r['steps'] for r in rows])), 1),
        'mean_efficiency': round(float(np.mean([r['efficiency'] for r in rows])), 3),
        'mean_min_clear_m': round(float(np.mean([r['min_clear_m'] for r in rows])), 3),
    }
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--model', required=True)
    ap.add_argument('--mode', choices=['hybrid', 'e2e'], required=True)
    ap.add_argument('--tag', required=True, help='output file tag')
    ap.add_argument('--lookahead', type=float, default=None,
                    help='hybrid carrot horizon [m]; <=0 hands the policy the final '
                         'goal while still using the A* path (B1); default = 0.8')
    ap.add_argument('--block-corridor', action='store_true',
                    help='plan the A* route around the shuttle lane (B detour)')
    ap.add_argument('--no-dynamic', action='store_true',
                    help='ablation: disable the shuttle obstacle (static diagonal set)')

    ap.add_argument('--out-dir', default=os.path.join(REPO, 'eval', 'results'))
    args = ap.parse_args()

    from stable_baselines3 import PPO
    from rl2d.env import FactoryNavEnv

    env = FactoryNavEnv(MAP, mode=args.mode, dynamic_obstacle=not args.no_dynamic,
                        random_obstacles=False, seed=EP_SEED0,
                        lookahead_m=args.lookahead,
                        block_corridor=args.block_corridor)
    model = PPO.load(args.model, device='cpu')

    episodes = []
    for i in range(N_PER_DIR):
        episodes.append(('A_LLR_UR', DIR_A, EP_SEED0 + i))
    for i in range(N_PER_DIR):
        episodes.append(('B_UR_LLR', DIR_B, EP_SEED0 + 100 + i))

    rows = []
    for tag, (start_w, goal_w), seed in episodes:
        r = run_one(model, env, start_w, goal_w, seed)
        r['dir'] = tag
        r['seed'] = seed
        rows.append(r)
        print(f"{tag} seed={seed}: success={r['success']} coll={r['collision']} "
              f"steps={r['steps']} eff={r['efficiency']} clear={r['min_clear_m']}",
              flush=True)

    summary = {
        'model': args.model,
        'mode': args.mode,
        'tag': args.tag,
        'dynamic_obstacle': not args.no_dynamic,
        'lookahead_m': args.lookahead,
        'block_corridor': bool(args.block_corridor),
        'overall': summarise(rows),
        'dir_A_LLR_UR': summarise([r for r in rows if r['dir'] == 'A_LLR_UR']),
        'dir_B_UR_LLR': summarise([r for r in rows if r['dir'] == 'B_UR_LLR']),
    }
    os.makedirs(args.out_dir, exist_ok=True)
    jpath = os.path.join(args.out_dir, f'eval50_{args.tag}.json')
    cpath = os.path.join(args.out_dir, f'eval50_{args.tag}.csv')
    with open(jpath, 'w') as fh:
        json.dump({'summary': summary, 'episodes': rows}, fh, indent=2)
    with open(cpath, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(json.dumps(summary, indent=2), flush=True)
    print(f'wrote {jpath} / {cpath}', flush=True)


if __name__ == '__main__':
    main()
