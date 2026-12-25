# -*- coding: utf-8 -*-
"""world <-> map coordinate transformation.

The transformation was confirmed by verify_map.py (free_spots in factory_map_verify.json
matched world coordinates in the original handoff point by point; formulas numerically verified, error < 0.01 m):

    p_map   = R(+θ) @ (p_world - ROOM_CENTER_WORLD) + ROOM_CENTER_IN_MAP
    p_world = R(-θ) @ (p_map - ROOM_CENTER_IN_MAP) + ROOM_CENTER_WORLD

where theta = MAP_ALIGN_THETA_DEG.
"""
import math

from .constants import (MAP_ALIGN_THETA_DEG, ROOM_CENTER_IN_MAP,
                        ROOM_CENTER_WORLD)

_TH = math.radians(MAP_ALIGN_THETA_DEG)
_C, _S = math.cos(_TH), math.sin(_TH)


def world_to_map(x, y, yaw=0.0):
    """World-frame (x,y,yaw) -> map-frame (x,y,yaw)."""
    dx = x - ROOM_CENTER_WORLD[0]
    dy = y - ROOM_CENTER_WORLD[1]
    mx = _C * dx - _S * dy + ROOM_CENTER_IN_MAP[0]
    my = _S * dx + _C * dy + ROOM_CENTER_IN_MAP[1]
    return mx, my, yaw + _TH


def map_to_world(x, y, yaw=0.0):
    """Map-frame (x,y,yaw) -> world-frame (x,y,yaw)."""
    dx = x - ROOM_CENTER_IN_MAP[0]
    dy = y - ROOM_CENTER_IN_MAP[1]
    wx = _C * dx + _S * dy + ROOM_CENTER_WORLD[0]
    wy = -_S * dx + _C * dy + ROOM_CENTER_WORLD[1]
    return wx, wy, yaw - _TH
