"""Reuse the original Office endpoint markers at a replay case's actual poses."""

from pxr import Usd, UsdGeom, UsdPhysics


def set_route_markers(stage, start_xy, goal_xy):
    """Move the legacy floor markers in the replay's session layer."""
    endpoints = {"start": start_xy, "goal_ring": goal_xy, "goal_inner": goal_xy}
    with Usd.EditContext(stage, stage.GetSessionLayer()):
        root = stage.GetPrimAtPath("/World/Markers")
        if not root.IsValid():
            raise ValueError("The Office scene is missing its route markers")
        root.SetActive(True)
        for child in root.GetAllChildren():
            child.SetActive(child.GetName() in endpoints)
        for name, xy in endpoints.items():
            prim = root.GetChild(name)
            if not prim.IsValid() or prim.HasAPI(UsdPhysics.CollisionAPI):
                raise ValueError(f"Expected a collision-free Office endpoint marker {name}")
            translation, = [
                op for op in UsdGeom.Xformable(prim).GetOrderedXformOps()
                if op.GetOpType() == UsdGeom.XformOp.TypeTranslate
            ]
            origin = translation.Get()
            translation.Set(type(origin)(float(xy[0]), float(xy[1]), origin[2]))
    return {"start_xy": list(start_xy), "goal_xy": list(goal_xy)}
