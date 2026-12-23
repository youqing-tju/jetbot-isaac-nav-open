#!/usr/bin/env python3
"""Export an RGB-D v2 scene without changing the RGB v1 camera."""

from pathlib import Path

from pxr import UsdGeom


REPO = Path(__file__).resolve().parents[1]
SRC = REPO / "scene/c_office_rgb_v1.usd"
OUT = REPO / "scene/c_office_rgbd_v2.usd"
CAMERA = "/World/jetbot/front_rgb"


def main():
    from pxr import Usd

    stage = Usd.Stage.Open(str(SRC))
    if stage is None:
        raise RuntimeError(f"Cannot open source scene: {SRC}")
    camera = UsdGeom.Camera(stage.GetPrimAtPath(CAMERA))
    if not camera.GetPrim().IsValid():
        raise RuntimeError(f"RGB camera is missing: {CAMERA}")
    expected = {
        "focalLength": 16.0,
        "horizontalAperture": 20.955,
        "verticalAperture": 15.716,
    }
    for name, value in expected.items():
        actual = camera.GetPrim().GetAttribute(name).Get()
        if actual is None or abs(float(actual) - value) > 1e-6:
            raise RuntimeError(f"Camera {name} changed: {actual} != {value}")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    stage.GetRootLayer().Export(str(OUT))
    print(f"RGBD_SCENE_WROTE {OUT}")


if __name__ == "__main__":
    main()
