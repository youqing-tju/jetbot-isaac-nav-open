import omni
from pxr import Usd, UsdGeom, Gf

# =========================================================
# Isaac Sim 4.5
# Clear old Transform animation from moving_obstacle_1
# =========================================================

OBSTACLE_PATH = "/World/moving_obstacle_1"

RESET_X = 3.0
RESET_Y = 0.0
RESET_Z = 0.5

stage = omni.usd.get_context().get_stage()
prim = stage.GetPrimAtPath(OBSTACLE_PATH)

if not prim.IsValid():
    raise RuntimeError("Cannot find obstacle: " + OBSTACLE_PATH)

print("Found obstacle:", OBSTACLE_PATH)

# 1) Remove all time samples from xformOp:* attributes.
# This keeps the default rotation/scale values.
removed_total = 0

for attr in prim.GetAttributes():
    name = attr.GetName()

    if not name.startswith("xformOp:"):
        continue

    times = attr.GetTimeSamples()

    if times:
        print("Clearing keyframes:", name, "times =", times)

        for t in times:
            attr.ClearAtTime(Usd.TimeCode(t))
            removed_total += 1

print("Total keyframes cleared:", removed_total)

# 2) Find the existing translate/transform op.
xformable = UsdGeom.Xformable(prim)
ops = xformable.GetOrderedXformOps()

translate_op = None
transform_op = None

for op in ops:
    if op.GetOpType() == UsdGeom.XformOp.TypeTranslate and translate_op is None:
        translate_op = op

    if op.GetOpType() == UsdGeom.XformOp.TypeTransform and transform_op is None:
        transform_op = op

# 3) Reset position.
if translate_op is not None:
    print("Using Translate Op:", translate_op.GetOpName())
    translate_op.Set(
        Gf.Vec3d(RESET_X, RESET_Y, RESET_Z),
        Usd.TimeCode.Default()
    )

elif transform_op is not None:
    print("Using Transform Op:", transform_op.GetOpName())

    current_matrix = transform_op.Get(Usd.TimeCode.Default())

    if current_matrix is None:
        current_matrix = Gf.Matrix4d(1.0)
    else:
        current_matrix = Gf.Matrix4d(current_matrix)

    current_matrix.SetTranslate(
        Gf.Vec3d(RESET_X, RESET_Y, RESET_Z)
    )

    transform_op.Set(
        current_matrix,
        Usd.TimeCode.Default()
    )

else:
    raise RuntimeError(
        "No usable Translate or Transform XformOp was found. "
        "Please send a screenshot of the Script Editor output."
    )

print("Position reset to:")
print("X =", RESET_X)
print("Y =", RESET_Y)
print("Z =", RESET_Z)

# 4) Stop timeline.
timeline = omni.timeline.get_timeline_interface()
timeline.stop()
timeline.set_current_time(0.0)

# 5) Save USD.
root_layer = stage.GetRootLayer()

try:
    root_layer.Save()
    print("USD saved:", root_layer.realPath or root_layer.identifier)
except Exception as e:
    print("Auto-save failed. Please press Ctrl+S manually.")
    print("Reason:", e)

print("--------------------------------")
print("Old Transform animation cleanup finished.")
print("Next:")
print("1. Close and reopen Isaac Sim.")
print("2. Open factory_dynamic_1.usd.")
print("3. Do NOT run any Python.")
print("4. Click Play directly and test.")
print("--------------------------------")
