import omni
from pxr import UsdGeom, Gf

# =========================================================
# Isaac Sim 4.5
# moving_obstacle_1 沿 Y 轴往复移动
#
# X：保持当前值不变
# Y：-0.5 ~ 1.0 m
# Z：保持当前值不变
# 速度：1 m/s
# =========================================================

OBSTACLE_PATH = "/World/moving_obstacle_1"

Y_MIN = -0.5
Y_MAX = 1.0
SPEED = 1.0

stage = omni.usd.get_context().get_stage()
prim = stage.GetPrimAtPath(OBSTACLE_PATH)

if not prim.IsValid():
    raise RuntimeError("找不到障碍物: " + OBSTACLE_PATH)

# 直接找已有的 Translate Op，避免 XformCommonAPI 警告
xformable = UsdGeom.Xformable(prim)
ops = xformable.GetOrderedXformOps()

translate_op = None
for op in ops:
    if op.GetOpType() == UsdGeom.XformOp.TypeTranslate:
        translate_op = op
        break

if translate_op is None:
    raise RuntimeError("没有找到 xformOp:translate")

# 读取当前坐标
pos = translate_op.Get()
if pos is None:
    pos = Gf.Vec3d(3.0, 0.0, 0.5)

X = float(pos[0])
Y = float(pos[1])
Z = float(pos[2])

# 如果当前 Y 超出范围，先放回范围内
if Y < Y_MIN:
    Y = Y_MIN
elif Y > Y_MAX:
    Y = Y_MAX

direction = 1  # 1: Y增大；-1: Y减小

print("找到障碍物:", OBSTACLE_PATH)
print("X 固定:", X)
print("Y 范围:", Y_MIN, "到", Y_MAX)
print("Z 固定:", Z)
print("速度:", SPEED, "m/s")


def move_obstacle(event):
    global Y, direction

    timeline = omni.timeline.get_timeline_interface()

    # 只有 Play 时才移动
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

    # X、Z不变，只改Y
    translate_op.Set(Gf.Vec3d(X, Y, Z))


# 注册每帧更新
app = omni.kit.app.get_app()

subscription = app.get_update_event_stream().create_subscription_to_pop(
    move_obstacle,
    name="MovingObstacleY_Final"
)

print("--------------------------------")
print("Y轴往复移动脚本已启动")
print("现在点击 Play")
print("--------------------------------")
