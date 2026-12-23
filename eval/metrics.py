# -*- coding: utf-8 -*-
"""Episode metric computation from recorded trajectory CSVs (pure python, no ROS)."""
from __future__ import annotations

import csv
import math

from atomlib.constants import ROBOT_RADIUS

COLLISION_MARGIN = 0.01      # min_scan below radius - margin counts as contact


def read_trajectory(csv_path):
    with open(csv_path, newline='', encoding='utf-8') as fh:
        rows = list(csv.DictReader(fh))
    return {k: [float(r[k]) for r in rows] for k in rows[0]} if rows else {}


def compute_episode_metrics(csv_path, goal_xy, goal_tol=0.25):
    """Judge one measured leg from its CSV (world-frame columns)."""
    cols = read_trajectory(csv_path)
    if not cols or len(cols['t_sim']) < 2:
        return {'error': 'trajectory too short', 'reached': False, 'collision': False}
    xs, ys = cols['x'], cols['y']
    ws = cols['w']
    scans = cols['min_scan']
    dists = [math.hypot(x - goal_xy[0], y - goal_xy[1]) for x, y in zip(xs, ys)]
    path_length = sum(math.hypot(b - a, d - c)
                      for a, c, b, d in zip(xs[:-1], ys[:-1], xs[1:], ys[1:]))
    dw = [abs(b - a) for a, b in zip(ws[:-1], ws[1:])]
    min_scan = min(scans)
    return {
        'reached': min(dists) <= goal_tol,
        'min_dist_to_goal': round(min(dists), 3),
        'final_dist_to_goal': round(dists[-1], 3),
        'collision': min_scan < ROBOT_RADIUS - COLLISION_MARGIN,
        'min_scan': round(min_scan, 3),
        'path_length_m': round(path_length, 3),
        'sim_seconds': round(cols['t_sim'][-1] - cols['t_sim'][0], 2),
        'smoothness_mean_abs_dw': round(sum(dw) / len(dw), 4) if dw else 0.0,
        'samples': len(xs),
    }


def aggregate(results):
    """Per-method aggregates over a list of episode result dicts."""
    by_method = {}
    for r in results:
        by_method.setdefault(r['method'], []).append(r)
    out = {}
    for method, items in by_method.items():
        n = len(items)
        valid = [i for i in items if 'metrics' in i]
        out[method] = {
            'episodes': n,
            'success_rate': sum(1 for i in items if i.get('success')) / n,
            'collision_rate': sum(1 for i in valid
                                  if i['metrics'].get('collision')) / max(len(valid), 1),
            'mean_path_length_m': _mean([i['metrics']['path_length_m'] for i in valid
                                         if 'path_length_m' in i['metrics']]),
            'mean_sim_seconds': _mean([i['metrics']['sim_seconds'] for i in valid
                                       if 'sim_seconds' in i['metrics']]),
            'mean_smoothness': _mean([i['metrics']['smoothness_mean_abs_dw']
                                      for i in valid
                                      if 'smoothness_mean_abs_dw' in i['metrics']]),
        }
    return out


def _mean(values):
    values = list(values)
    return round(sum(values) / len(values), 3) if values else None
