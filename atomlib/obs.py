# -*- coding: utf-8 -*-
"""Shared observation construction for the RL policy.

Training (rl2d/env.py) and deployment (nav_rl/hybrid_planner.py, e2e_planner.py)
MUST build identical observations, so both sides call build_obs() from here.

Layout (365 float32):
    [0:360]   scan ranges, clipped to [0, SCAN_MAX], non-finite -> SCAN_MAX, /SCAN_MAX
    [360]     rho   = min(distance to goal, SCAN_MAX) / SCAN_MAX
    [361]     sin(theta_goal - yaw)
    [362]     cos(theta_goal - yaw)
    [363]     v / V_MAX
    [364]     w / W_MAX
"""
import math

import numpy as np

from .constants import (OBS_DIM, SCAN_BEAMS, SCAN_MAX, V_MAX, W_MAX)


def wrap(angle):
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def scan_to_obs(ranges):
    """Raw LaserScan-style ranges (any length close to 360) -> normalised 360 vector."""
    r = np.asarray(ranges, dtype=np.float32)
    if r.shape[0] != SCAN_BEAMS:
        out = np.full(SCAN_BEAMS, SCAN_MAX, dtype=np.float32)
        n = min(SCAN_BEAMS, r.shape[0])
        out[:n] = r[:n]
        r = out
    r = np.where(np.isfinite(r), r, SCAN_MAX)
    np.clip(r, 0.0, SCAN_MAX, out=r)
    return r / SCAN_MAX


def goal_obs(goal_x, goal_y, x, y, yaw):
    """Goal position expressed relative to the robot -> (rho, sin, cos)."""
    dx, dy = goal_x - x, goal_y - y
    rho = min(math.hypot(dx, dy), SCAN_MAX) / SCAN_MAX
    theta = wrap(math.atan2(dy, dx) - yaw)
    return rho, math.sin(theta), math.cos(theta)


def build_obs(ranges, goal_x, goal_y, x, y, yaw, v, w):
    """Full 365-dim observation vector (see module docstring)."""
    obs = np.empty(OBS_DIM, dtype=np.float32)
    obs[:SCAN_BEAMS] = scan_to_obs(ranges)
    obs[SCAN_BEAMS], obs[SCAN_BEAMS + 1], obs[SCAN_BEAMS + 2] = \
        goal_obs(goal_x, goal_y, x, y, yaw)
    obs[SCAN_BEAMS + 3] = np.clip(v / V_MAX, -1.0, 1.0)
    obs[SCAN_BEAMS + 4] = np.clip(w / W_MAX, -1.0, 1.0)
    return obs
