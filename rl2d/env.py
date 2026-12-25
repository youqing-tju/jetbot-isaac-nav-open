# -*- coding: utf-8 -*-
"""Gymnasium environment mirroring the factory navigation task for PPO training.

Two modes share one policy architecture (atomlib.obs, 365-dim):
  * mode="hybrid" -- the observation goal is a lookahead sub-goal on an A* global
    path (deployment: nav_rl/hybrid_planner.py consumes Nav2's global path the same
    way).  Localization noise is small (AMCL-grade).
  * mode="e2e"    -- the observation goal is the final goal and the pose estimate
    accumulates drift (deployment: nav_rl/e2e_planner.py runs on raw /odom).

Domain randomisation per episode: random start/goal (>= 3 m apart, A*-solvable),
optional extra obstacle boxes (same generator as the Isaac variant scenes), scan
noise, pose noise/drift.  Dynamics are ideal unicycle at 10 Hz, matching /cmd_vel.
"""
import math

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from atomlib import frames
from atomlib.constants import (OBS_DIM, ROBOT_RADIUS, SCAN_BEAMS, SCAN_MAX,
                               SCAN_MIN, V_BACK, V_MAX, W_MAX)
from atomlib.obs import build_obs, wrap
from atomlib.pathutil import polyline_lookahead

from . import spawn
from .factory2d import FactoryMap

DT = 0.1                    # 10 Hz control, matches the real chain
GOAL_TOL = 0.2              # arrival radius used by the policy-side nodes
LOOKAHEAD = 0.8             # hybrid sub-goal distance along the global path
REPLAN_CTE = 0.6            # hybrid: replan the A* path once off-track beyond this
REPLAN_MIN_INTERVAL = 10    # steps between replans (A* cost bound)

# Dynamic obstacles (2026-10-11 decision: static only for mapping; training/evaluation require dynamics):
# Same corridor and dimensions as Isaac scene movable_obstacle_1 (x 2.5-3.5, thickness 0.5),
# center traverses y in [-0.5,1.0] at 1.0 m/s (triangle wave, same parameters as load_factory.py),
# random phase per episode. Stamp into grid each frame -> enters both 360-beam scan and collision checks.
DYN_BOX_X = (2.5, 3.5)      # world-frame corridor footprint
DYN_BOX_SY = 0.5            # box depth (y extent)
DYN_Y_RANGE = (-0.5, 1.0)   # centre travel range (Isaac Y_MIN/Y_MAX)
DYN_SPEED = 1.0             # m/s along y
DYN_EXCLUDE_MARGIN = 0.25   # Margin separating static boxes / start / goal from corridor

# Method B corridor detour: planner map blocks full moving-obstacle corridor (A* detours),
# while perception map contains only actual current obstacles to avoid phantom walls.
CORRIDOR_BLOCK_BOX = (0.5 * (DYN_BOX_X[0] + DYN_BOX_X[1]),
                      0.5 * (DYN_Y_RANGE[0] + DYN_Y_RANGE[1]),
                      DYN_BOX_X[1] - DYN_BOX_X[0],
                      (DYN_Y_RANGE[1] - DYN_Y_RANGE[0]) + DYN_BOX_SY)


def _rects_overlap(ax0, ay0, ax1, ay1, bx0, by0, bx1, by1):
    return not (ax1 < bx0 or bx1 < ax0 or ay1 < by0 or by1 < ay0)


def _pt_in_rect(p, rect):
    return rect[0] <= p[0] <= rect[2] and rect[1] <= p[1] <= rect[3]


def dyn_corridor_world():
    """World-frame exclusion corridor (padded) for static boxes and start/goal."""
    return (DYN_BOX_X[0] - ROBOT_RADIUS - DYN_EXCLUDE_MARGIN,
            DYN_Y_RANGE[0] - DYN_BOX_SY / 2 - ROBOT_RADIUS - DYN_EXCLUDE_MARGIN,
            DYN_BOX_X[1] + ROBOT_RADIUS + DYN_EXCLUDE_MARGIN,
            DYN_Y_RANGE[1] + DYN_BOX_SY / 2 + ROBOT_RADIUS + DYN_EXCLUDE_MARGIN)


class FactoryNavEnv(gym.Env):
    metadata = {'render_modes': []}

    # ---------------------------------------------------------------- dynamic box
    def _dyn_center_y(self):
        """Triangle-wave centre position at the current episode time (steps*DT)."""
        span = DYN_Y_RANGE[1] - DYN_Y_RANGE[0]
        s = (self.steps * DT * DYN_SPEED + self._dyn_phase) % (2.0 * span)
        return DYN_Y_RANGE[0] + (s if s <= span else 2.0 * span - s)

    def _dyn_box(self):
        """Current dynamic box as (cx, cy, sx, sy) in WORLD metres."""
        cx = 0.5 * (DYN_BOX_X[0] + DYN_BOX_X[1])
        return (cx, self._dyn_center_y(), DYN_BOX_X[1] - DYN_BOX_X[0], DYN_BOX_SY)

    def _obs_map(self):
        """Occupancy map for raycast/collision: episode static map + dynamic box."""
        if not self.dynamic_obstacle:
            return self.fmap
        if self._obs_map_cache is None or self._obs_map_step != self.steps:
            self._obs_map_cache = self.fmap.with_boxes([self._dyn_box()])
            self._obs_map_step = self.steps
        return self._obs_map_cache

    def __init__(self, map_yaml, mode='e2e', obstacle_seed=None, random_obstacles=True,
                 max_steps=600, scan_noise=0.02, seed=0,
                 fixed_episode=None, dynamic_obstacle=False, cross_bias=0.0,
                 lookahead_m=None, cte_penalty=True, block_corridor=False):
        """fixed_episode: optional dict(start=(x,y,yaw), goal=(x,y), boxes=[...]) in
        WORLD frame; when set, reset() always replays this episode (eval).
        dynamic_obstacle: shuttle a 1.0x0.5 m box up and down the movable-obstacle
        corridor (x 2.5-3.5, centre y in [-0.5,1.0] at 1.0 m/s, random phase per
        episode).  It is stamped into the occupancy grid every frame, so it shows
        up in the 360-beam scan and collides like any other obstacle."""
        super().__init__()
        assert mode in ('hybrid', 'e2e')
        self.mode = mode
        self.base_map = FactoryMap.from_yaml(map_yaml)
        self.obstacle_seed = obstacle_seed
        self.random_obstacles = random_obstacles
        self.dynamic_obstacle = dynamic_obstacle
        self.cross_bias = float(cross_bias)
        # hybrid carrot horizon: None -> LOOKAHEAD; <=0 -> the final goal
        self.lookahead_m = None if lookahead_m is None else float(lookahead_m)
        self.cte_penalty = bool(cte_penalty)
        self.block_corridor = bool(block_corridor)
        self.max_steps = max_steps
        self.scan_noise = scan_noise
        self.fixed_episode = fixed_episode
        self._seed0 = seed
        self.rng = np.random.default_rng(seed)
        self._dyn_phase = 0.0
        self._obs_map_cache = None
        self._obs_map_step = -1

        self.observation_space = spaces.Box(0.0, 1.0, shape=(OBS_DIM,), dtype=np.float32)
        # expose velocity limits; obs velocities are normalised into [-1, 1] anyway
        self.observation_space.low[SCAN_BEAMS + 3:] = -1.0
        self.action_space = spaces.Box(
            low=np.array([-V_BACK, -W_MAX], dtype=np.float32),
            high=np.array([V_MAX, W_MAX], dtype=np.float32))

        self._episode_counter = 0
        self._reset_state()

    # ------------------------------------------------------------------ episodes
    def _sample(self):
        ep_rng = self.rng
        boxes = []
        if self.obstacle_seed is not None:
            boxes = spawn.obstacle_boxes_for_seed(self.obstacle_seed, self.base_map, count=2)
        elif self.random_obstacles:
            n = int(ep_rng.integers(0, 3))                      # 0..2 boxes
            if n:
                seed = int(ep_rng.integers(1, 1_000_000))
                try:
                    boxes = spawn.obstacle_boxes_for_seed(seed, self.base_map, count=n)
                except RuntimeError:
                    boxes = []
        if self.dynamic_obstacle:
            cx0, cy0, cx1, cy1 = dyn_corridor_world()
            boxes = [b for b in boxes if not _rects_overlap(
                b[0] - b[2] / 2, b[1] - b[3] / 2, b[0] + b[2] / 2, b[1] + b[3] / 2,
                cx0, cy0, cx1, cy1)]
        fmap = self.base_map.with_boxes(boxes) if boxes else self.base_map
        crossed = None
        if self.dynamic_obstacle and self.cross_bias > 0.0 and ep_rng.random() < self.cross_bias:
            # curriculum: force a shuttle-lane crossing so the policy actually
            # sees the avoidance problem (see spawn.sample_episode_crossing)
            cross_x = (DYN_BOX_X[0] - ROBOT_RADIUS - DYN_EXCLUDE_MARGIN,
                       DYN_BOX_X[1] + ROBOT_RADIUS + DYN_EXCLUDE_MARGIN)
            crossed = spawn.sample_episode_crossing(ep_rng, fmap, cross_x, min_dist=3.0)
        start_map, goal_map = crossed if crossed else \
            spawn.sample_episode(ep_rng, fmap, min_dist=3.0)
        if self.dynamic_obstacle:
            # start/goal must stay clear of the shuttle corridor (padded)
            for _ in range(20):
                pts = [frames.map_to_world(start_map[0], start_map[1])[:2],
                       frames.map_to_world(goal_map[0], goal_map[1])[:2]]
                inside = any(_pt_in_rect(p, dyn_corridor_world()) for p in pts)
                if not inside:
                    break
                start_map, goal_map = spawn.sample_episode(ep_rng, fmap, min_dist=3.0)
        yaw = math.atan2(goal_map[1] - start_map[1], goal_map[0] - start_map[0])
        yaw += float(ep_rng.normal(0.0, 0.3))                   # not perfectly aimed
        return fmap, boxes, (start_map[0], start_map[1], wrap(yaw)), goal_map

    def _fixed(self):
        ep = self.fixed_episode
        boxes = list(ep.get('boxes', []))
        fmap = self.base_map.with_boxes(boxes) if boxes else self.base_map
        sx, sy, syaw = ep['start']
        gx, gy = ep['goal']
        start_map = frames.world_to_map(sx, sy, syaw)
        goal_map = frames.world_to_map(gx, gy)[:2]
        return fmap, boxes, start_map, goal_map

    def _reset_state(self):
        self.fmap = self.base_map
        self.boxes = []
        self.pose = (0.0, 0.0, 0.0)
        self.est = (0.0, 0.0, 0.0)      # localization estimate the policy can see
        self.goal = (0.0, 0.0)
        self.path = None                # hybrid global path (map frame)
        self.v = 0.0
        self.w = 0.0
        self.steps = 0
        self.travelled = 0.0
        self.prev_dist = 0.0
        self._drift = np.zeros(3)       # accumulating odom offset (e2e)
        self._w_prev = 0.0
        self._obs_map_cache = None
        self._obs_map_step = -1

    # ------------------------------------------------------------------ gym API
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self.rng = np.random.default_rng((self._seed0, seed))
        self._reset_state()
        if self.fixed_episode is not None:
            self.fmap, self.boxes, self.pose, self.goal = self._fixed()
        else:
            self.fmap, self.boxes, self.pose, self.goal = self._sample()
        self.est = self.pose
        self._drift = np.zeros(3)
        # planning map: optionally treat the whole shuttle corridor as blocked so
        # the A* route goes around it (sensing map stays truthful)
        self.plan_map = (self.fmap.with_boxes([CORRIDOR_BLOCK_BOX])
                         if self.block_corridor else self.fmap)
        if self.dynamic_obstacle:
            self._dyn_phase = float(self.rng.uniform(0.0, 2.0 * (DYN_Y_RANGE[1] - DYN_Y_RANGE[0])))
        if self.mode == 'hybrid':
            self.path, _ = spawn.global_path(self.plan_map, self.pose[:2], self.goal)
            if self.path is None:
                # should not happen (sample_episode proves solvability); resample once
                return self.reset(seed=int(self.rng.integers(1 << 30)))
        self.prev_dist = math.hypot(self.goal[0] - self.pose[0],
                                    self.goal[1] - self.pose[1])
        self._episode_counter += 1
        return self._observe(), self._info(False, False)

    def _subgoal(self):
        """True lookahead carrot: projection onto the path + LOOKAHEAD metres.

        2026-10-11 bug fix (see atomlib/pathutil.py for the full write-up): the
        old rule picked the first vertex >= LOOKAHEAD away in a straight line,
        which flips backwards once the robot passes the path start; the policy
        answered with ~0.2 m spinning circles (hybrid 0% on the diagonal set).
        Shared with nav_rl/hybrid_planner.py so training and deployment agree.
        """
        look = LOOKAHEAD if self.lookahead_m is None else self.lookahead_m
        if look is not None and look <= 0.0:
            # B1 long-horizon variant: hand the policy the FINAL goal while the
            # A* path is still used for planning/replanning
            return self.goal
        if self.path is None or len(self.path) < 2:
            return self.goal
        carrot = polyline_lookahead(self.path, self.est[0], self.est[1], look)
        return self.goal if carrot is None else carrot

    def _cte(self):
        """Cross-track error of the TRUE pose to the global path (metres)."""
        if self.path is None or len(self.path) < 2:
            return 0.0
        px, py = self.pose[0], self.pose[1]
        a = self.path[:-1]
        b = self.path[1:]
        ab = b - a
        t = ((px - a[:, 0]) * ab[:, 0] + (py - a[:, 1]) * ab[:, 1]) / \
            np.maximum((ab ** 2).sum(axis=1), 1e-9)
        t = np.clip(t, 0.0, 1.0)
        closest = a + t[:, None] * ab
        return float(np.hypot(closest[:, 0] - px, closest[:, 1] - py).min())

    def _observe(self):
        ranges = self._obs_map().raycast(*self.pose)
        finite = ranges[np.isfinite(ranges)]
        self._last_scan_min = float(finite.min()) if finite.size else math.inf
        if self.scan_noise:
            noisy = ranges + self.rng.normal(0.0, self.scan_noise, size=ranges.shape)
            ranges = np.where(np.isfinite(ranges), noisy, ranges)
        gx, gy = (self._subgoal() if self.mode == 'hybrid' else self.goal)
        ex, ey, eyaw = self.est
        return build_obs(ranges, gx, gy, ex, ey, eyaw, self.v, self.w)

    def _info(self, success, collision):
        return {
            'success': success,
            'collision': collision,
            'dist_to_goal': math.hypot(self.goal[0] - self.pose[0],
                                       self.goal[1] - self.pose[1]),
            'travelled': self.travelled,
            'steps': self.steps,
            'pose_map': tuple(self.pose),
            'goal_map': tuple(self.goal),
            'cte': self._cte() if self.mode == 'hybrid' else None,
            'dyn_box': tuple(self._dyn_box()) if self.dynamic_obstacle else None,
            'scan_min': getattr(self, '_last_scan_min', math.inf),
        }

    def step(self, action):
        v = float(np.clip(action[0], -V_BACK, V_MAX))
        w = float(np.clip(action[1], -W_MAX, W_MAX))
        x, y, yaw = self.pose
        nx = x + v * math.cos(yaw) * DT
        ny = y + v * math.sin(yaw) * DT
        nyaw = wrap(yaw + w * DT)

        # advance the world clock first so the dynamic obstacle is evaluated at
        # the new frame (it travels 0.1 m/step at 1 m/s — one frame of lag in
        # collision would be a systematic 0.1 m detection bias)
        self.steps += 1
        collision = not self._obs_map().is_free(nx, ny, ROBOT_RADIUS)
        if not collision:
            self.travelled += math.hypot(nx - x, ny - y)
            self.pose = (nx, ny, nyaw)
        else:
            self.pose = (x, y, nyaw)      # blocked translation, rotation still happens

        # pose estimate the policy is allowed to see
        if self.mode == 'hybrid':
            self.est = (self.pose[0] + self.rng.normal(0, 0.01),
                        self.pose[1] + self.rng.normal(0, 0.01),
                        wrap(self.pose[2] + self.rng.normal(0, 0.005)))
        else:
            self._drift += self.rng.normal(0.0, [0.004, 0.004, 0.002])
            self.est = (self.pose[0] + self._drift[0],
                        self.pose[1] + self._drift[1],
                        wrap(self.pose[2] + self._drift[2]))

        self.v, self.w = v, w

        # hybrid: the global path was computed at reset; a local controller that
        # cuts corners or gets pushed off-route would otherwise chase a stale
        # path forever (2026-10-10 night diagnosis: mean CTE 1.3-1.9 m, zero
        # recovery, 80-90% timeouts).  Replan from the current estimate whenever
        # the cross-track error exceeds REPLAN_CTE — mirrors what Nav2's global
        # planner does for plan B.
        if self.mode == 'hybrid' and self.path is not None:
            since = self.steps - getattr(self, '_last_replan', 0)
            if self._cte() > REPLAN_CTE and since >= REPLAN_MIN_INTERVAL:
                try:
                    new_path, _ = spawn.global_path(self.plan_map, self.est[:2], self.goal)
                except RuntimeError:
                    new_path = None
                self._last_replan = self.steps  # rate-limit attempts, also on failure
                if new_path is not None:
                    self.path = new_path

        dist = math.hypot(self.goal[0] - self.pose[0], self.goal[1] - self.pose[1])
        success = dist < GOAL_TOL and not collision
        timeout = self.steps >= self.max_steps
        terminated = success or collision
        truncated = timeout and not terminated

        reward = 5.0 * (self.prev_dist - dist)          # progress on the true distance
        self.prev_dist = dist
        # Anti-stalling constraint (parallel project v1 lesson): total time penalty for max_steps of standing still >= collision penalty,
        # otherwise PPO learns not to move because stalling is cheaper than collision.
        reward -= 0.02                                   # time: 600 stationary steps = -12 versus collision -10
        # Stronger anti-stall (2026-10-10 diagnosis: hybrid landscape where movement without progress was worse than standing still
        # converged to v~0 local optimum -- ep1/ep2 mean_v 0.04). Crawl penalty makes standing still cost -0.07/step
        # (600 steps = -42, much worse than collision -10), making movement strictly preferable to stalling.
        if v < 0.1:
            reward -= 0.05
        reward -= 0.05 * abs(w - getattr(self, '_w_prev', 0.0))  # smoothness
        self._w_prev = w
        if self.mode == 'hybrid' and self.cte_penalty:
            reward -= 0.1 * min(self._cte(), 0.5)        # stay near the global path
        if success:
            reward += 20.0                               # Arrival reward must substantially outweigh episode time costs.
        if collision:
            reward -= 10.0

        return self._observe(), float(reward), terminated, truncated, \
            self._info(success, collision)
