# -*- coding: utf-8 -*-
"""world ↔ map 坐标变换。

变换关系已由 verify_map.py 实测确认（factory_map_verify.json 的 free_spots
与交接文档世界坐标逐点对上，本模块公式经数值验证，误差 < 0.01 m）：

    p_map   = R(+θ) @ (p_world - ROOM_CENTER_WORLD) + ROOM_CENTER_IN_MAP
    p_world = R(-θ) @ (p_map - ROOM_CENTER_IN_MAP) + ROOM_CENTER_WORLD

其中 θ = MAP_ALIGN_THETA_DEG。
"""
import math

from .constants import (MAP_ALIGN_THETA_DEG, ROOM_CENTER_IN_MAP,
                        ROOM_CENTER_WORLD)

_TH = math.radians(MAP_ALIGN_THETA_DEG)
_C, _S = math.cos(_TH), math.sin(_TH)


def world_to_map(x, y, yaw=0.0):
    """世界系 (x,y,yaw) → map 系 (x,y,yaw)。"""
    dx = x - ROOM_CENTER_WORLD[0]
    dy = y - ROOM_CENTER_WORLD[1]
    mx = _C * dx - _S * dy + ROOM_CENTER_IN_MAP[0]
    my = _S * dx + _C * dy + ROOM_CENTER_IN_MAP[1]
    return mx, my, yaw + _TH


def map_to_world(x, y, yaw=0.0):
    """map 系 (x,y,yaw) → 世界系 (x,y,yaw)。"""
    dx = x - ROOM_CENTER_IN_MAP[0]
    dy = y - ROOM_CENTER_IN_MAP[1]
    wx = _C * dx + _S * dy + ROOM_CENTER_WORLD[0]
    wy = -_S * dx + _C * dy + ROOM_CENTER_WORLD[1]
    return wx, wy, yaw - _TH
