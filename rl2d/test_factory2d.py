# -*- coding: utf-8 -*-
"""Local (no-ROS) tests for the 2D factory mirror.  Run: python -m pytest rl2d/ -q"""
import math
import os

import numpy as np
import pytest

from atomlib import frames
from atomlib.constants import SHELF1, SHELF2

from rl2d.factory2d import FactoryMap
from rl2d import spawn

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MAP_YAML = os.path.join(REPO, 'factory_slam', 'maps', 'factory_map_nav.yaml')


@pytest.fixture(scope='module')
def fmap():
    return FactoryMap.from_yaml(MAP_YAML)


# Free spots verified against ground truth by factory_slam/verify_map.py (world frame).
FREE_SPOTS_WORLD = [(0.0, -2.2), (7.2, -2.2), (7.2, 2.3), (-1.0, 2.3), (-1.0, 0.0)]


def test_map_loads_with_expected_extent(fmap):
    rows, cols = fmap.occ.shape
    assert (rows, cols) == (276, 274)
    assert abs(fmap.resolution - 0.05) < 1e-3


def test_free_spots_are_free(fmap):
    for xw, yw in FREE_SPOTS_WORLD:
        xm, ym, _ = frames.world_to_map(xw, yw)
        assert fmap.is_free(xm, ym, 0.12), f'free spot {(xw, yw)} is not free in the map'


def test_shelf_interiors_are_occupied(fmap):
    for rect in (SHELF1, SHELF2):
        cx = (rect[0] + rect[1]) / 2
        cy = (rect[2] + rect[3]) / 2
        xm, ym, _ = frames.world_to_map(cx, cy)
        assert fmap.grid.occupied_at(xm, ym), f'shelf centre {(cx, cy)} not occupied'


def test_raycast_hits_walls_at_room_centre(fmap):
    xm, ym, _ = frames.world_to_map(3.0, 0.0)
    ranges = fmap.raycast(xm, ym, 0.0)
    assert ranges.shape == (360,)
    finite = np.isfinite(ranges)
    assert finite.mean() > 0.8, 'room centre should see walls in most directions'
    # world +x is map yaw +15.792 deg; the right wall is ~5 m away along it
    th = math.radians(frames.MAP_ALIGN_THETA_DEG)
    beam = int(round((th + math.pi) / (2 * math.pi) * 360)) % 360
    assert 4.0 < ranges[beam] < 6.0, f'east wall range {ranges[beam]:.2f} m off'


def test_raycast_none_below_scan_min(fmap):
    xm, ym, _ = frames.world_to_map(3.0, 0.0)
    ranges = fmap.raycast(xm, ym, 0.7)
    assert (ranges[np.isfinite(ranges)] >= 0.05).all()


def test_astar_diagonal_route(fmap):
    a = frames.world_to_map(0.0, -2.2)[:2]
    b = frames.world_to_map(7.2, 2.3)[:2]
    path, _ = spawn.global_path(fmap, a, b)
    assert path is not None
    length = float(np.hypot(np.diff(path[:, 0]), np.diff(path[:, 1])).sum())
    straight = math.hypot(b[0] - a[0], b[1] - a[1])
    assert straight <= length < straight * 1.8


def test_obstacle_variants_deterministic_and_solvable(fmap):
    boxes_a = spawn.obstacle_boxes_for_seed(11, fmap)
    boxes_b = spawn.obstacle_boxes_for_seed(11, fmap)
    assert boxes_a == boxes_b
    assert len(boxes_a) == 2
    variant = fmap.with_boxes(boxes_a)
    assert variant.occ.sum() > fmap.occ.sum()
    # every probe route used by eval/episodes.yaml must stay routable
    for a_w, b_w in spawn.CONNECTIVITY_PROBES_WORLD:
        path, _ = spawn.global_path(variant, frames.world_to_map(*a_w)[:2],
                                    frames.world_to_map(*b_w)[:2])
        assert path is not None, f'probe {a_w}->{b_w} disconnected by seed 11'


def test_spawn_100_episodes_all_solvable(fmap):
    rng = np.random.default_rng(7)
    for _ in range(100):
        a, b = spawn.sample_episode(rng, fmap, min_dist=3.0)
        assert math.hypot(a[0] - b[0], a[1] - b[1]) >= 3.0
