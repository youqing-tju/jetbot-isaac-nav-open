import omni
from pxr import UsdGeom, Gf

# =========================================================
# Isaac Sim 4.5
# moving_obstacle_1 moves back and forth along Y axis
#
# X: preserve current value
# Y：-0.5 ~ 1.0 m
# Z: preserve current value
# Speed: 1 m/s
# =========================================================

OBSTACLE_PATH = "/World/moving_obstacle_1"

Y_MIN = -0.5
Y_MAX = 1.0
SPEED = 1.0

stage = omni.usd.get_context().get_stage()
prim = stage.GetPrimAtPath(OBSTACLE_PATH)

if not prim.IsValid():
    raise RuntimeError("Obstacle not found: " + OBSTACLE_PATH)

# Find existing Translate Op directly to avoid XformCommonAPI warnings
xformable = UsdGeom.Xformable(prim)
ops = xformable.GetOrderedXformOps()

translate_op = None
for op in ops:
    if op.GetOpType() == UsdGeom.XformOp.TypeTranslate:
        translate_op = op
        break

if translate_op is None:
    raise RuntimeError("Missing xformOp:translate")

# Read current coordinates
pos = translate_op.Get()
if pos is None:
    pos = Gf.Vec3d(3.0, 0.0, 0.5)

X = float(pos[0])
Y = float(pos[1])
Z = float(pos[2])

# If current Y is out of range, move it back into range first
if Y < Y_MIN:
    Y = Y_MIN
elif Y > Y_MAX:
    Y = Y_MAX

direction = 1  # 1: increasing Y; -1: decreasing Y

print("Obstacle found:", OBSTACLE_PATH)
print("X fixed:", X)
print("Y range:", Y_MIN, "to", Y_MAX)
print("Z fixed:", Z)
print("Speed:", SPEED, "m/s")


def move_obstacle(event):
    global Y, direction

    timeline = omni.timeline.get_timeline_interface()

    # Move only during playback
    if not timeline.is_playing():
        return

    dt = event.payload.get("dt", 1.0 / 60.0)

    Y += direction * SPEED * dt

    if Y >= Y_MAX:
        Y = Y_MAX
        direction = -1
    elif Y <= Y_MIN:
        Y = Y_MIN
        direction = 1

    # Change only Y; preserve X and Z
    translate_op.Set(Gf.Vec3d(X, Y, Z))


# Register per-frame update
app = omni.kit.app.get_app()

subscription = app.get_update_event_stream().create_subscription_to_pop(
    move_obstacle,
    name="MovingObstacleY_Final"
)

print("--------------------------------")
print("Y-axis back-and-forth motion script started")
print("Click Play now")
print("--------------------------------")
