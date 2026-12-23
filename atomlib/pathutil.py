# -*- coding: utf-8 -*-
"""Shared polyline lookahead helper (training + deployment must agree).

Introduced 2026-10-11 to fix the hybrid sub-goal rule.  Two bugs lived in the
old inline versions (rl2d/env.py::_subgoal, nav_rl/hybrid_planner.py):

  1. "first vertex whose straight-line distance to the estimate is >= LOOKAHEAD"
     flips backwards once the robot drives past the path start (the start vertex
     becomes the farthest candidate) -> the carrot alternated start/mid/goal and
     the policy spun in place.  Measured: hybrid 0% on the diagonal eval set.
  2. A* + smoothing leaves very few vertices (often 3 for a straight diagonal),
     so any vertex-based rule degenerates into "drive at the next corner"
     (~4.7 m ahead) instead of a true 0.8 m carrot.

Fix: project the reference point onto the polyline and walk LOOKAHEAD metres
along it, interpolating inside segments.  Dense or sparse inputs behave alike.
"""
from __future__ import annotations

import numpy as np


def polyline_lookahead(path, px, py, lookahead):
    """Point ``lookahead`` metres along ``path`` from the projection of (px,py).

    path: (N,2) array-like of map-frame waypoints, N >= 2.
    Returns a length-2 np.ndarray; the path end is returned when it is shorter
    than the requested lookahead.
    """
    p = np.asarray(path, dtype=float)
    if p.ndim != 2 or p.shape[0] < 2 or p.shape[1] < 2:
        return None
    p = p[:, :2]
    if lookahead <= 0.0:
        return p[0]

    a, b = p[:-1], p[1:]
    ab = b - a
    denom = np.maximum((ab ** 2).sum(axis=1), 1e-12)
    t = ((px - a[:, 0]) * ab[:, 0] + (py - a[:, 1]) * ab[:, 1]) / denom
    t = np.clip(t, 0.0, 1.0)
    proj = a + t[:, None] * ab
    k = int(np.argmin(np.hypot(proj[:, 0] - px, proj[:, 1] - py)))

    seg = float(np.hypot(ab[k, 0], ab[k, 1]))
    if seg < 1e-9:
        return p[-1]
    remaining_on_segment = seg * (1.0 - float(t[k]))
    if remaining_on_segment >= lookahead:
        tt = float(t[k]) + lookahead / seg
        return a[k] + tt * ab[k]

    acc = remaining_on_segment
    for i in range(k + 1, len(p) - 1):
        seg = float(np.hypot(ab[i, 0], ab[i, 1]))
        if seg < 1e-9:
            continue
        if acc + seg >= lookahead:
            tt = (lookahead - acc) / seg
            return a[i] + tt * ab[i]
        acc += seg
    return p[-1]
