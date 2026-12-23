# -*- coding: utf-8 -*-
"""Local tests for the Gymnasium env.  No ROS, no torch needed."""
import os

import numpy as np
import pytest

from atomlib.constants import OBS_DIM, SCAN_BEAMS

from rl2d.env import FactoryNavEnv

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MAP_YAML = os.path.join(REPO, 'factory_slam', 'maps', 'factory_map_nav.yaml')


def make_env(mode, **kw):
    kw.setdefault('random_obstacles', False)
    return FactoryNavEnv(MAP_YAML, mode=mode, **kw)


def test_obs_shape_and_range():
    env = make_env('e2e')
    obs, info = env.reset(seed=1)
    assert obs.shape == (OBS_DIM,)
    assert obs.dtype == np.float32
    assert (obs >= -1.0).all() and (obs <= 1.0).all()
    assert (obs[:SCAN_BEAMS] >= 0.0).all()


def test_reset_deterministic():
    env = make_env('e2e')
    _, i1 = env.reset(seed=42)
    _, i2 = env.reset(seed=42)
    assert i1['pose_map'] == i2['pose_map']
    assert i1['goal_map'] == i2['goal_map']


def test_step_moves_forward():
    env = make_env('e2e')
    env.reset(seed=2)
    before = np.array(env.pose[:2])
    for _ in range(10):
        obs, r, term, trunc, info = env.step(np.array([0.3, 0.0], dtype=np.float32))
        if term or trunc:
            break
    after = np.array(env.pose[:2])
    assert not np.allclose(before, after)


def test_driving_into_wall_collides():
    env = make_env('e2e')
    env.reset(seed=3)
    # teleport next to the right wall facing it (map frame coordinates)
    from atomlib import frames
    import math
    xm, ym, yawm = frames.world_to_map(7.6, 0.0, 0.0)   # wall at x=8, facing +x world
    env.pose = (xm, ym, yawm)
    env.est = env.pose
    collided = False
    for _ in range(200):
        obs, r, term, trunc, info = env.step(np.array([0.3, 0.0], dtype=np.float32))
        if info['collision']:
            collided = True
            break
        if trunc:
            break
    assert collided


def test_hybrid_has_global_path_and_subgoal():
    env = make_env('hybrid')
    env.reset(seed=5)
    assert env.path is not None and len(env.path) >= 2
    sub = env._subgoal()
    d = np.hypot(sub[0] - env.pose[0], sub[1] - env.pose[1])
    assert d >= 0.5   # lookahead sub-goal is not on top of the robot


def test_episode_terminates_at_latest_on_timeout():
    env = make_env('e2e', max_steps=20)
    env.reset(seed=6)
    done = False
    for _ in range(25):
        obs, r, term, trunc, info = env.step(np.array([0.0, 0.5], dtype=np.float32))
        done = term or trunc
        if done:
            break
    assert done
