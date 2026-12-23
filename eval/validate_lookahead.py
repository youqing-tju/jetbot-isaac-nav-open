#!/usr/bin/env python3
"""Independent validation of the hybrid lookahead fix (2026-10-11).

A 20-line pure-pursuit controller (NO learning) is run on both diagonals:
  * without the shuttle obstacle it must reach the goal  -> proves the path /
    sub-goal / reward plumbing is correct after the polyline_lookahead fix;
  * with the shuttle it must collide                      -> proves the dynamic
    obstacle genuinely requires an adaptive policy.
Before the fix even the static case failed (the carrot flipped backwards).

    python3 eval/validate_lookahead.py
"""
from __future__ import annotations

import math
import sys

import numpy as np

sys.path.insert(0, '/home/admin/jetbot-isaac-nav')

from atomlib.frames import map_to_world
from atomlib.obs import wrap
from rl2d import spawn
from rl2d.env import FactoryNavEnv

MAP = '/home/admin/jetbot-isaac-nav/factory_slam/maps/factory_map_nav.yaml'
DIAGONALS = {'A_LLR_UR': ((0.0, -2.2), (7.2, 2.3)),
             'B_UR_LLR': ((7.2, 2.3), (0.0, -2.2))}


def pure_pursuit(env):
    gx, gy = env._subgoal()
    x, y, yaw = env.pose
    bearing = wrap(math.atan2(gy - y, gx - x) - yaw)
    v = 0.3 if abs(bearing) < 0.8 else 0.12
    return np.array([v, float(np.clip(2.5 * bearing, -1.5, 1.5))])


def main():
    ok = True
    for dyn in (False, True):
        env = FactoryNavEnv(MAP, mode='hybrid', dynamic_obstacle=dyn,
                            random_obstacles=False, seed=20000)
        for name, (start, goal) in DIAGONALS.items():
            env.fixed_episode = {'start': (start[0], start[1], 0.0), 'goal': goal}
            env.reset(seed=20000)
            env.pose = (env.pose[0], env.pose[1],
                        math.atan2(env.goal[1] - env.pose[1], env.goal[0] - env.pose[0]))
            env.est = env.pose
            env.path, _ = spawn.global_path(env.fmap, env.pose[:2], env.goal)
            env.prev_dist = math.hypot(env.goal[0] - env.pose[0], env.goal[1] - env.pose[1])
            done = False
            while not done and env.steps < 600:
                _, _, term, trunc, info = env.step(pure_pursuit(env))
                done = term or trunc
            wx, wy = map_to_world(*env.pose[:2])[:2]
            print(f"dynamic={dyn!s:5s} {name}: success={info['success']} "
                  f"collision={info['collision']} steps={env.steps} "
                  f"final=({wx:.2f},{wy:.2f}) d_goal={info['dist_to_goal']:.2f}")
            if dyn:
                ok &= info['collision']            # dumb controller must hit the shuttle
            else:
                ok &= info['success']              # path plumbing must work
    print('PASS' if ok else 'FAIL')
    raise SystemExit(0 if ok else 1)


if __name__ == '__main__':
    main()
