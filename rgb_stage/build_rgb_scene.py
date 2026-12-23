#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""在 c_office_lite 上安装机器人前向 RGB 相机，冻结为 scene/c_office_rgb_v1.usd。

相机挂在 /World/jetbot（机器人根节点）下，随机器人平移/旋转。
局部基（机器人坐标系）：
  camera X(右)  -> 机器人 -Y
  camera Y(上)  -> 机器人 +Z
  camera Z(后)  -> 机器人 -X   （即 -Z 朝机器人 +X，水平前视）
安装位置：机器人原点前 0.09 m、上 0.10 m。
分辨率 640x480，焦距 16 mm，水平/垂直光圈 20.955/15.716 mm。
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
    # 行向量约定：前 3 行是 camera 局部 X/Y/Z 在机器人坐标系的像
    m = Gf.Matrix4d(0.0, -1.0, 0.0, 0.0,
                    0.0, 0.0, 1.0, 0.0,
                    -1.0, 0.0, 0.0, 0.0,
                    0.09, 0.0, 0.13, 1.0)
    # 下俯 5°：绕相机 X 轴 -5°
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
