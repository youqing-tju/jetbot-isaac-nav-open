#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Install a forward-facing RGB camera on c_office_lite and freeze as scene/c_office_rgb_v1.usd.

Camera is attached beneath /World/jetbot (robot root), following robot translation and rotation.
Local basis (robot frame):
  camera X (right) -> robot -Y
  camera Y (up) -> robot +Z
  camera Z (back) -> robot -X (i.e. -Z faces robot +X, level forward view)
Mounting position: 0.09 m ahead of robot origin and 0.10 m above.
Resolution 640x480, focal length 16 mm, horizontal/vertical aperture 20.955/15.716 mm.
"""
from __future__ import annotations
import math
import os
from pxr import Gf, Usd, UsdGeom

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(REPO, 'scenes', 'c_office_lite.usd')
OUT = os.path.join(REPO, 'scene', 'c_office_rgb_v1.usd')
CAM = '/World/jetbot/front_rgb'


def main():
    stage = Usd.Stage.Open(SRC)
    cam = UsdGeom.Camera.Define(stage, CAM)
    cam.CreateFocalLengthAttr(16.0)
    cam.CreateHorizontalApertureAttr(20.955)
    cam.CreateVerticalApertureAttr(15.716)
    cam.CreateClippingRangeAttr(Gf.Vec2f(0.05, 200.0))
    cam.CreateProjectionAttr(UsdGeom.Tokens.perspective)
    # Row-vector convention: first three rows are local camera X/Y/Z expressed in robot frame.
    m = Gf.Matrix4d(0.0, -1.0, 0.0, 0.0,
                    0.0, 0.0, 1.0, 0.0,
                    -1.0, 0.0, 0.0, 0.0,
                    0.09, 0.0, 0.13, 1.0)
    # Pitch down 5 degrees: -5 degrees around camera X axis.
    c, s5 = math.cos(math.radians(5.0)), math.sin(math.radians(5.0))
    rx = Gf.Matrix4d(1, 0, 0, 0,
                     0, c, -s5, 0,
                     0, s5, c, 0,
                     0, 0, 0, 1)
    m = rx * m
    x = UsdGeom.Xformable(cam)
    x.ClearXformOpOrder()
    x.AddTransformOp().Set(m)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    stage.GetRootLayer().Export(OUT)
    print('WROTE', OUT)


if __name__ == '__main__':
    main()
