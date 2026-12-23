# -*- coding: utf-8 -*-
"""PPO training for the 2D factory env (runs on the cloud CPU).

Borrows the training-loop discipline validated on the sibling projects
(solar_isaac multi-drone PPO and the jetbot SB3 run):
  * SubprocVecEnv with the spawn start method;
  * VecMonitor for episode statistics;
  * PERIODIC deterministic evaluation on fixed seeds during training; the best
    snapshot is selected by score = success_rate - 0.5 * collision_rate, so the
    shipped model is not just the last one;
  * resume keeps the timestep counter (--resume + reset_num_timesteps=False);
  * training history JSON + EWMA curves PNG next to the model.

    python3 rl2d/train.py --mode hybrid --steps 2000000 --envs 16
    python3 rl2d/train.py --mode e2e --steps 2000000 --envs 16 --resume <ckpt.zip>

Artifacts in rl2d/models/: ppo_<mode>.zip (best), ppo_<mode>_final.zip,
checkpoints/<mode>/, tensorboard/<mode>/, train_<mode>.json/png.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS = os.path.join(REPO, 'rl2d', 'models')


def _base_callback():
    from stable_baselines3.common.callbacks import BaseCallback
    return BaseCallback


class PeriodicEvalCallback:
    """SB3 callback: fixed-seed deterministic eval + best-model snapshot."""

    def __init__(self, map_yaml, mode, eval_episodes, eval_freq, best_path, log,
                 dynamic=False, cross_bias=0.0, block_corridor=False,
                 lookahead_m=None):
        BaseCallback = _base_callback()
        outer = self

        class _Cb(BaseCallback):
            def _on_step(inner_self):
                if inner_self.n_calls % eval_freq == 0:
                    outer.evaluate(inner_self.model)
                return True

        self._cb = _Cb()
        self.map_yaml = map_yaml
        self.mode = mode
        self.dynamic = dynamic
        self.cross_bias = cross_bias
        self.block_corridor = block_corridor
        self.lookahead_m = lookahead_m
        self.eval_episodes = eval_episodes
        self.best_path = best_path
        self.best_score = -np.inf
        self.log = log          # list, appended in place

    def evaluate(self, model):
        from rl2d.env import FactoryNavEnv
        env = FactoryNavEnv(self.map_yaml, mode=self.mode, random_obstacles=True,
                            seed=777, dynamic_obstacle=self.dynamic,
                            cross_bias=0.0,      # periodic eval stays uniform
                            block_corridor=self.block_corridor,
                            lookahead_m=self.lookahead_m)
        succ, coll, steps = [], [], []
        for i in range(self.eval_episodes):
            obs, _ = env.reset(seed=1000 + i)
            done = False
            while not done:
                action, _ = model.predict(obs, deterministic=True)
                obs, _, terminated, truncated, info = env.step(action)
                done = terminated or truncated
            succ.append(bool(info['success']))
            coll.append(bool(info['collision']))
            steps.append(info['steps'])
        env.close()
        sr, cr = float(np.mean(succ)), float(np.mean(coll))
        score = sr - 0.5 * cr
        entry = {'steps': int(model.num_timesteps),
                 'success_rate': sr, 'collision_rate': cr,
                 'mean_steps': float(np.mean(steps)), 'score': score}
        self.log.append(entry)
        marker = ''
        if score > self.best_score:
            self.best_score = score
            model.save(self.best_path)
            marker = '  <-- new best'
        print(f'[eval] success={sr:.0%} collision={cr:.0%} score={score:.3f}{marker}',
              flush=True)

    @property
    def callback(self):
        return self._cb


class HistoryCallback:
    """Collects Monitor episode info for the final training curves."""

    def __init__(self):
        BaseCallback = _base_callback()
        outer = self

        class _Cb(BaseCallback):
            def _on_step(inner_self):
                for info in inner_self.locals.get('infos', []):
                    ep = info.get('episode')
                    if ep:
                        outer.episodes.append(
                            {'r': float(ep['r']), 'l': int(ep['l']),
                             't': int(inner_self.num_timesteps)})
                return True

        self._cb = _Cb()
        self.episodes = []

    @property
    def callback(self):
        return self._cb


def save_curves(history, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(3, 1, figsize=(9, 10), sharex=False)
    t = [e['t'] for e in history['episodes']]
    if t:
        rew = np.array([e['r'] for e in history['episodes']])
        length = np.array([e['l'] for e in history['episodes']])

        def ewma(x, w=0.95):
            out = np.empty_like(x, dtype=float)
            acc = x[0]
            for i, v in enumerate(x):
                acc = w * acc + (1 - w) * v
                out[i] = acc
            return out

        axes[0].plot(t, rew, alpha=0.25, color='tab:blue')
        axes[0].plot(t, ewma(rew), color='tab:blue')
        axes[0].set_ylabel('episode reward')
        axes[1].plot(t, length, alpha=0.25, color='tab:gray')
        axes[1].plot(t, ewma(length), color='tab:gray')
        axes[1].set_ylabel('episode steps')
        axes[1].set_xlabel('timesteps')
    ev = history['evals']
    if ev:
        x = list(range(1, len(ev) + 1))
        axes[2].plot(x, [e['success_rate'] for e in ev], 'o-', color='tab:green',
                     label='success')
        axes[2].plot(x, [e['collision_rate'] for e in ev], 's-', color='tab:red',
                     label='collision')
        axes[2].axhline(0.70, ls='--', color='tab:green', alpha=0.5)
        axes[2].set_ylabel('fixed-seed eval')
        axes[2].set_xlabel('eval round')
        axes[2].set_ylim(-0.05, 1.05)
        axes[2].legend()
    fig.tight_layout()
    fig.savefig(path, dpi=110)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--mode', choices=['hybrid', 'e2e'], required=True)
    ap.add_argument('--steps', type=int, default=2_000_000)
    ap.add_argument('--envs', type=int, default=16)
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--map', dest='map_yaml',
                    default=os.path.join(REPO, 'factory_slam', 'maps', 'factory_map_nav.yaml'))
    ap.add_argument('--out', default=None)
    ap.add_argument('--resume', default=None, help='checkpoint zip; keeps the step counter')
    ap.add_argument('--finetune', action='store_true',
                    help='with --resume: weight hot-start with a FRESH step counter'
                    ' (policy/optimizer state loaded, num_timesteps reset to 0)')

    ap.add_argument('--eval-freq', type=int, default=50_000,
                    help='learner steps between deterministic evals')
    ap.add_argument('--eval-episodes', type=int, default=10)
    ap.add_argument('--cross-bias', type=float, default=0.0,
                    help='fraction of episodes forced to cross the shuttle lane')
    ap.add_argument('--lookahead', type=float, default=None,
                    help='hybrid carrot horizon [m]; <=0 = final goal')
    ap.add_argument('--block-corridor', action='store_true',
                    help='plan the A* route around the shuttle lane (B detour)')
    ap.add_argument('--no-cte-penalty', action='store_true',
                    help='drop the -0.1*min(cte,0.5) path-hugging penalty')
    ap.add_argument('--dynamic', action='store_true',
                    help='enable the y-shuttle dynamic obstacle (train+eval envs)')

    args = ap.parse_args()

    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import CallbackList, CheckpointCallback
    from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor

    from rl2d.env import FactoryNavEnv

    def make(rank):
        def _init():
            return FactoryNavEnv(args.map_yaml, mode=args.mode,
                                 random_obstacles=True, seed=args.seed * 1000 + rank,
                                 dynamic_obstacle=args.dynamic,
                                 cross_bias=args.cross_bias,
                                 lookahead_m=args.lookahead,
                                 cte_penalty=not args.no_cte_penalty,
                                 block_corridor=args.block_corridor)
        return _init

    venv = VecMonitor(SubprocVecEnv([make(i) for i in range(args.envs)],
                                    start_method='spawn'))
    best_path = args.out or os.path.join(MODELS, f'ppo_{args.mode}.zip')
    ckpt_dir = os.path.join(MODELS, 'checkpoints', args.mode)
    tb_dir = os.path.join(MODELS, 'tensorboard')
    for d in (MODELS, ckpt_dir):
        os.makedirs(d, exist_ok=True)

    policy_kwargs = dict(net_arch=[256, 256])
    if args.resume:
        model = PPO.load(args.resume, env=venv, device='cpu', tensorboard_log=tb_dir)
        print(f'[train] resume from {args.resume}')
        if args.finetune:
            model.num_timesteps = 0   # hot-start: fresh budget for --steps
            print('[train] finetune mode: step counter reset')

    else:
        model = PPO('MlpPolicy', venv, policy_kwargs=policy_kwargs, device='cpu',
                    n_steps=1024, batch_size=2048, learning_rate=3e-4,
                    gamma=0.99, gae_lambda=0.95, clip_range=0.2, ent_coef=0.005,
                    seed=args.seed, verbose=1, tensorboard_log=tb_dir)

    history = {'episodes': [], 'evals': []}
    periodic = PeriodicEvalCallback(args.map_yaml, args.mode, args.eval_episodes,
                                    args.eval_freq, best_path, history['evals'],
                                    dynamic=args.dynamic,
                                    cross_bias=args.cross_bias,
                                    block_corridor=args.block_corridor,
                                    lookahead_m=args.lookahead)
    hist_cb = HistoryCallback()
    history['episodes'] = hist_cb.episodes
    callbacks = CallbackList([
        periodic.callback,
        hist_cb.callback,
        CheckpointCallback(save_freq=200_000 // args.envs, save_path=ckpt_dir,
                           name_prefix='ppo'),
    ])

    model.learn(total_timesteps=args.steps, callback=callbacks,
                reset_num_timesteps=args.resume is None,
                tb_log_name=args.mode)
    model.save(best_path.replace('.zip', '_final.zip'))
    venv.close()

    hist_path = (args.out.replace('.zip', '') + '.history.json') if args.out \
        else os.path.join(MODELS, f'train_{args.mode}.json')
    with open(hist_path, 'w') as fh:
        json.dump(history, fh, indent=2)
    png_path = hist_path.replace('.json', '.png')
    save_curves(history, png_path)
    print(f'model(best): {best_path}')
    print(f'history: {hist_path}  curves: {png_path}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
