"""Mount the Office policy camera on the simulated JetBot chassis."""

from pxr import Gf, UsdGeom


def mount_fusion_camera(stage, source_path: str, chassis_path: str) -> str:
    source = UsdGeom.Camera.Get(stage, source_path)
    chassis = stage.GetPrimAtPath(chassis_path)
    if not source or not chassis.IsValid():
        raise ValueError("The Office camera and JetBot chassis must exist")

    path = chassis.GetPath().AppendChild("fusion_front_rgb")
    camera = UsdGeom.Camera.Define(stage, path)
    for name in (
        "projection", "focalLength", "horizontalAperture", "verticalAperture",
        "horizontalApertureOffset", "verticalApertureOffset", "clippingRange",
    ):
        camera.GetPrim().GetAttribute(name).Set(source.GetPrim().GetAttribute(name).Get())

    mount = source.GetLocalTransformation()
    offset = mount.ExtractTranslation()
    # Match the height relative to the chassis used in Lab training.
    mount.SetTranslateOnly(Gf.Vec3d(offset[0], offset[1], 0.21))
    camera.MakeMatrixXform().Set(mount)
    return str(path)
