# -*- coding: utf-8 -*-
"""Minimal SE(2) pose algebra (x, y, yaw tuples), shared by recorder/orchestration."""
import math


def inv(p):
    x, y, yaw = p
    c, s = math.cos(yaw), math.sin(yaw)
    return (-c * x - s * y, s * x - c * y, -yaw)


def compose(a, b):
    ax, ay, ayaw = a
    bx, by, byaw = b
    c, s = math.cos(ayaw), math.sin(ayaw)
    return (ax + c * bx - s * by, ay + s * bx + c * by, ayaw + byaw)


def wrap(angle):
    return (angle + math.pi) % (2.0 * math.pi) - math.pi
