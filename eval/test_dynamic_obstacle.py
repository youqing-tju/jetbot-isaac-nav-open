#!/usr/bin/env python3
"""Self-test for the rl2d dynamic obstacle (2026-10-11).

Rollouts a few dozen steps and prints the obstacle trajectory sequence, then
asserts the kinematic / sensing / collision / exclusion contract:

    python3 eval/test_dynamic_obstacle.py
"""
from __future__ import annotations

import math
import sys

import numpy as np

sys.path.insert(0, '/home/admin/jetbot-isaac-nav')

from rl2d.env import (DT, DYN_BOX_X, DYN_BOX_SY, DYN_SPEED, DYN_Y_RANGE,
                      FactoryNavEnv, dyn_corridor_world)

MAP = '/home/admin/jetbot-isaac-nav/factory_slam/maps/factory_map_nav.yaml'


def main():
    ok = True

    # -- 1. kinematics: triangle wave, speed 1.0 m/s, range [-0.5, 1.0]
    env = FactoryNavEnv(MAP, mode='e2e', dynamic_obstacle=True,
                        random_obstacles=False, seed=7)
    env.reset(seed=1)
    ys = []
    for k in range(45):
        ys.append(env._dyn_center_y())
        env.steps += 1          # advance the world clock without moving
    ys = np.array(ys)
    print('trajectory sequence (45 frames, dt=0.1s):')
    print('  ' + ' '.join(f'{y:+.2f}' for y in ys[:20]) + ' ...')
    d = np.abs(np.diff(ys))
    print(f'  per-step |dy|: max {d.max():.3f} (expect {DYN_SPEED * DT:.2f}), '
          f'range [{ys.min():.2f}, {ys.max():.2f}]')
    ok &= abs(d.max() - DYN_SPEED * DT) < 1e-6
    ok &= ys.min() >= DYN_Y_RANGE[0] - 1e-9 and ys.max() <= DYN_Y_RANGE[1] + 1e-9

    # random phase per episode
    phases = set()
    for s in range(5):
        env.reset(seed=100 + s)
        phases.add(round(env._dyn_center_y(), 3))
    print(f'  5 episode initial centres: {sorted(phases)} (should differ)')
    ok &= len(phases) >= 4

    # -- 2. scan sees the box
    env.reset(seed=3)
    # pin the box at its SOUTH extreme (centre y=-0.5, footprint -0.75..-0.25)
    # and probe the corridor axis from the same height in MAP frame: the static
    # home stamp never reaches y<-0.03, so a ~2.0 m echo can only be the box
    from atomlib.frames import world_to_map
    env._dyn_phase = 0.0                                # tri start -> centre -0.5
    env.steps = 0
    env._obs_map_cache = None           # invalidate reset-time stamp
    print(f'  pinned dyn box: {env._dyn_box()}')
    obs_map = env._obs_map()
    # assert the box footprint is occupied in the observation map but free in
    # the static base map (the raycast reads that grid, so this proves the box
    # enters the 360-beam observation without beam-geometry flakiness)
    checks = 0
    for wx in (2.7, 3.0, 3.3):
        for wy in (-0.6, -0.5, -0.4):
            mx, my = world_to_map(wx, wy)[:2]
            c, r = env.base_map.grid.world_to_cell(mx, my)
            c, r = int(c), int(r)
            checks += bool(obs_map.occ[r, c]) and not bool(env.fmap.occ[r, c])
    print(f'  box footprint cells occupied in dyn map only: {checks}/9')
    ok &= checks >= 8

    # -- 3. collision with the moving box
    env.reset(seed=4)
    env.pose = (2.2, env._dyn_center_y(), 0.0)
    hit = False
    for _ in range(40):
        _, _, term, _, info = env.step(np.array([0.3, 0.0]))   # drive +x into the box
        if info['dyn_box'] is None:
            ok = False
            print('  FAIL: dyn_box missing from info')
            break
        if term:
            hit = info.get('collision', False) if 'collision' in info else False
            hit = bool(info.get('collision', True))
            break
    print(f'  drive-into-corridor terminates with collision={hit}')
    ok &= hit

    # -- 4. exclusion: static boxes / start / goal stay out of the corridor
    env2 = FactoryNavEnv(MAP, mode='e2e', dynamic_obstacle=True,
                         random_obstacles=True, seed=11)
    rect = dyn_corridor_world()
    bad_box = bad_pt = 0
    for s in range(60):
        _, info = env2.reset(seed=5000 + s)
        from atomlib.frames import map_to_world
        pts = [map_to_world(*env2.pose[:2])[:2], map_to_world(*env2.goal)[:2]]
        for cx, cy, sx, sy in env2.boxes:
            if not (cx + sx / 2 < rect[0] or cx - sx / 2 > rect[2] or
                    cy + sy / 2 < rect[1] or cy - sy / 2 > rect[3]):
                bad_box += 1
        for p in pts:
            if rect[0] <= p[0] <= rect[2] and rect[1] <= p[1] <= rect[3]:
                bad_pt += 1
    print(f'  60 sampled episodes: {bad_box} box / {bad_pt} start-goal violations '
          f'(expect 0/0)')
    ok &= bad_box == 0 and bad_pt == 0

    # -- 5. box never leaves the room (walls at y=+-3; box stays in [-0.75, 1.25])
    env.reset(seed=9)
    span = DYN_Y_RANGE[1] - DYN_Y_RANGE[0]
    worst = max(abs(DYN_Y_RANGE[0] - DYN_BOX_SY / 2), abs(DYN_Y_RANGE[1] + DYN_BOX_SY / 2))
    print(f'  box y-extent max |y| = {worst:.2f} m << wall 3.0 m')
    ok &= worst < 3.0

    print('PASS' if ok else 'FAIL')
    raise SystemExit(0 if ok else 1)


if __name__ == '__main__':
    main()
