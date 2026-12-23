# -*- coding: utf-8 -*-
"""Local test for the trajectory plotting tool."""
import csv
import math
import os

import numpy as np
from PIL import Image

from eval.plot_trajectory import plot

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _write_csv(path, waypoints, collide_at=None):
    rows = []
    t = 0.0
    for i in range(len(waypoints) - 1):
        x0, y0 = waypoints[i]
        x1, y1 = waypoints[i + 1]
        for k in range(10):
            f = k / 10.0
            x, y = x0 + (x1 - x0) * f, y0 + (y1 - y0) * f
            yaw = math.atan2(y1 - y0, x1 - x0)
            min_scan = 0.05 if (collide_at is not None and i == collide_at and k == 5) else 0.8
            rows.append((t, x, y, yaw, 0.25, 0.0, min_scan))
            t += 0.1
    with open(path, 'w', newline='', encoding='utf-8') as fh:
        writer = csv.writer(fh)
        writer.writerow(['t_sim', 'x', 'y', 'yaw', 'v', 'w', 'min_scan'])
        writer.writerows(rows)
    return path


def test_plot_three_way_overlay(tmp_path):
    nav2 = _write_csv(str(tmp_path / 'nav2.csv'),
                      [(0.0, -2.2), (3.5, -2.2), (3.5, 2.3), (7.2, 2.3)])
    hybrid = _write_csv(str(tmp_path / 'hybrid.csv'),
                        [(0.0, -2.2), (3.4, -1.8), (3.6, 1.9), (7.2, 2.3)])
    e2e = _write_csv(str(tmp_path / 'e2e.csv'),
                     [(0.0, -2.2), (2.0, -1.0), (5.0, 1.0)], collide_at=1)
    out = str(tmp_path / 'fig.png')
    plot([(nav2, 'nav2'), (hybrid, 'hybrid'), (e2e, 'e2e')], out)

    assert os.path.getsize(out) > 10_000
    img = np.asarray(Image.open(out).convert('RGB')).reshape(-1, 3)
    assert (np.abs(img.astype(int) - np.array([30, 120, 255])).sum(axis=1) < 60).any(), 'blue missing'
    assert (np.abs(img.astype(int) - np.array([255, 140, 0])).sum(axis=1) < 60).any(), 'orange missing'
    assert (np.abs(img.astype(int) - np.array([0, 170, 60])).sum(axis=1) < 60).any(), 'green missing'
    assert (np.abs(img.astype(int) - np.array([220, 0, 0])).sum(axis=1) < 60).any(), 'collision cross missing'
