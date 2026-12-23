# -*- coding: utf-8 -*-
"""Fixed-seed evaluation of a trained policy in the 2D env.

Runs 50 deterministic episodes (seeds 1000..1049), reports the headline numbers and
enforces the gate for moving on to Isaac integration: success rate >= 70%.

    python3 rl2d/evaluate_2d.py --model rl2d/models/ppo_hybrid.zip --mode hybrid
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--model', required=True)
    ap.add_argument('--mode', choices=['hybrid', 'e2e'], required=True)
    ap.add_argument('--episodes', type=int, default=50)
    ap.add_argument('--map', dest='map_yaml',
                    default=os.path.join(REPO, 'factory_slam', 'maps', 'factory_map_nav.yaml'))
    ap.add_argument('--gate', type=float, default=0.70)
    ap.add_argument('--report', default=None)
    args = ap.parse_args()

    from stable_baselines3 import PPO

    from rl2d.env import FactoryNavEnv

    env = FactoryNavEnv(args.map_yaml, mode=args.mode, random_obstacles=True, seed=999)
    model = PPO.load(args.model, device='cpu')

    results = []
    for i in range(args.episodes):
        obs, _ = env.reset(seed=1000 + i)
        done = False
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, _, terminated, truncated, info = env.step(action)
            done = terminated or truncated
        results.append({
            'seed': 1000 + i,
            'success': bool(info['success']),
            'collision': bool(info['collision']),
            'travelled': round(info['travelled'], 3),
            'steps': info['steps'],
            'final_dist': round(info['dist_to_goal'], 3),
        })

    n = len(results)
    success_rate = sum(r['success'] for r in results) / n
    summary = {
        'model': args.model,
        'mode': args.mode,
        'episodes': n,
        'success_rate': success_rate,
        'collision_rate': sum(r['collision'] for r in results) / n,
        'mean_travelled': float(np.mean([r['travelled'] for r in results])),
        'mean_steps': float(np.mean([r['steps'] for r in results])),
        'gate': args.gate,
        'passed': success_rate >= args.gate,
        'results': results,
    }
    report = args.report or os.path.join(REPO, 'rl2d', 'models', f'eval2d_{args.mode}.json')
    with open(report, 'w') as fh:
        json.dump(summary, fh, indent=2)
    print(json.dumps({k: v for k, v in summary.items() if k != 'results'}, indent=2))
    print(f'report: {report}')
    if not summary['passed']:
        print(f'FAIL: success rate {success_rate:.0%} below the {args.gate:.0%} gate; '
              'keep training/tuning before Isaac integration.')
        return 1
    print('PASS: ready for Isaac integration.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
