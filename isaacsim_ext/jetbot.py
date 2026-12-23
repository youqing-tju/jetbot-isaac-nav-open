"""JetBot 装配：USD 加载、差速运动学、传感器挂载与读取。

运行环境：Isaac Sim 自带 python.sh（内部 Python 3.11）。
Isaac Sim 4.5 与 5.x 之间扩展路径有迁移，本文件对关键 import 做了双版本兼容；
若云端镜像版本不同导致 import 失败，优先改这里。
"""

from dataclasses import dataclass, field

import numpy as np

# JetBot USD 资产候选路径。第一个是云端镜像自带的本地资产（快、不依赖外网）；
# 后面是 NVIDIA 官方远程路径作为后备。镜像版本变化时更新此列表。
JETBOT_USD_CANDIDATES = [
    "/home/admin/isaacsim_assets/Assets/Isaac/4.5/Isaac/Robots/Jetbot/jetbot.usd",
    "https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/5.0/Isaac/Robots/Jetbot/jetbot.usd",
    "https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/4.5/Isaac/Robots/Jetbot/jetbot.usd",
]

# 差速运动学参数（单位 m）。数值取自 JetBot 常见配置，
# 首次上机后打开 stage 实测两轮关节横向间距，校准 WHEEL_BASE。
WHEEL_RADIUS = 0.03
WHEEL_BASE = 0.1125
MAX_LINEAR_VEL = 0.26   # m/s，JetBot 实测极速约 0.3
MAX_ANGULAR_VEL = 2.0   # rad/s

# 激光雷达参数：360 束 / 1° 分辨率 / 8m 量程，对齐 ROS2 侧常用配置。
LIDAR_NUM_BEAMS = 360
LIDAR_MIN_RANGE = 0.12
LIDAR_MAX_RANGE = 8.0

try:
    from isaacsim.robot.wheeled_robots.robots import WheeledRobot
    from isaacsim.robot.wheeled_robots.controllers.differential_controller import (
        DifferentialController,
    )
except ImportError:  # Isaac Sim <= 4.2 的旧命名空间
    from omni.isaac.wheeled_robots.robots import WheeledRobot
    from omni.isaac.wheeled_robots.controllers.differential_controller import (
        DifferentialController,
    )


@dataclass
class JetBotHandles:
    """run_sim / env 持有的机器人句柄集合。"""

    robot: object                      # WheeledRobot
    controller: object                 # DifferentialController
    prim_path: str = "/World/JetBot"
    lidar_prim_path: str = "/World/JetBot/chassis/lidar"
    camera_prim_path: str = "/World/JetBot/chassis/rgb_camera"
    extra: dict = field(default_factory=dict)


def spawn_jetbot(world, position=(0.0, 0.0, 0.0), prim_path="/World/JetBot") -> JetBotHandles:
    """把 JetBot USD 加载进 stage 并注册为 WheeledRobot。"""
    robot = None
    last_err = None
    for usd in JETBOT_USD_CANDIDATES:
        try:
            robot = world.scene.add(
                WheeledRobot(
                    prim_path=prim_path,
                    name="jetbot",
                    wheel_dof_names=["left_wheel_joint", "right_wheel_joint"],
                    create_robot=True,
                    usd_path=usd,
                    position=np.array(position),
                )
            )
            break
        except Exception as exc:  # 资产路径失效时尝试下一个候选
            last_err = exc
    if robot is None:
        raise RuntimeError(f"JetBot USD 全部候选路径加载失败，最后错误: {last_err}")

    controller = DifferentialController(
        name="diff_controller",
        wheel_radius=WHEEL_RADIUS,
        wheel_base=WHEEL_BASE,
        max_linear_speed=MAX_LINEAR_VEL,
        max_angular_speed=MAX_ANGULAR_VEL,
    )
    return JetBotHandles(robot=robot, controller=controller, prim_path=prim_path)


def add_lidar(handles: JetBotHandles, translation=(0.0, 0.0, 0.30),
              horizontal_resolution: float = 1.0) -> None:
    """在底盘上方挂一个 2D 激光雷达（range_sensor 物理雷达）。

    高度 z=0.30 是量出来的：jetbot.usd 的天线顶到 z=0.258，且其碰撞壳
    （convex hull）把天线也包了进去，低于 0.258 的扫描平面全方向自遮挡，
    代价地图把机器人标成致命障碍、DWB 无合法轨迹（实测踩坑）。
    """
    import omni.kit.commands

    ok, lidar_prim = omni.kit.commands.execute(
        "RangeSensorCreateLidar",
        path="/lidar",
        parent=handles.prim_path + "/chassis",
        min_range=LIDAR_MIN_RANGE,
        max_range=LIDAR_MAX_RANGE,
        draw_points=False,
        draw_lines=False,
        horizontal_fov=360.0,
        # 注意：该参数的实测语义是"每度角间隔对应的束数反比"，1.0 产出 720 点。
        # 要 360 点传 2.0。下游（ROS2 消息/RL 观测分箱）对点数自适应。
        horizontal_resolution=horizontal_resolution,
        # 必须是单环：vertical_fov>0 会生成上下两环（数据变成 720 点交错），
        # 下环打到自己底盘全是 min_range，且消息角度映射错乱（实测踩坑）
        vertical_fov=0.0,
        vertical_resolution=1.0,
        rotation_rate=0.0,
        high_lod=True,
        yaw_offset=0.0,
        enable_semantics=False,
    )
    if not ok:
        raise RuntimeError("RangeSensorCreateLidar 失败")
    from pxr import Gf

    # 注意两点：
    # 1. 命令返回值是 Lidar 传感器对象而不是 Usd.Prim，要用阶段路径重新取 prim；
    # 2. 生成的 prim 自带 xformOp:translate，直接改属性
    #    （用 AddTranslateOp 会撞 "already exists in xformOpOrder" 报错）。
    import omni.usd

    lidar_prim_path = handles.prim_path + "/chassis/lidar"
    prim = omni.usd.get_context().get_stage().GetPrimAtPath(lidar_prim_path)
    prim.GetAttribute("xformOp:translate").Set(Gf.Vec3d(*translation))
    handles.lidar_prim_path = lidar_prim_path


def read_lidar(handles: JetBotHandles) -> np.ndarray:
    """读取当前帧激光距离（米）。

    physx 雷达原始数据的第 0 束指向 -x（正后方）且逆时针排布
    （用 scripts/scan_align_probe.sh 对房间几何拟合验证，误差 0.09m），
    这里 roll 180° 统一成"第 0 束朝 +x"的常规约定，所有下游共用。
    """
    try:
        from isaacsim.sensors.physx import _range_sensor
        lidar_if = _range_sensor.acquire_lidar_sensor_interface()
    except ImportError:  # Isaac Sim <= 4.2
        from omni.isaac.range_sensor import _range_sensor
        lidar_if = _range_sensor.acquire_lidar_sensor_interface()

    data = lidar_if.get_linear_depth_data(handles.lidar_prim_path)
    scan = np.asarray(data, dtype=np.float32).reshape(-1)
    scan[~np.isfinite(scan)] = LIDAR_MAX_RANGE
    scan = np.clip(scan, LIDAR_MIN_RANGE, LIDAR_MAX_RANGE)
    return np.roll(scan, len(scan) // 2)


def add_camera(handles: JetBotHandles, resolution=(640, 480), translation=(0.10, 0.0, 0.12)):
    """挂 RGB-D 相机。返回 Camera 对象（get_rgba / get_depth 取图）。

    注意：jetbot.usd 自带 chassis/rgb_camera 作用域（里面是它自己的相机），
    直接占用该路径会报 "prim path does not correspond to a Camera prim"，
    所以我们的导航相机用独立路径 nav_camera。
    """
    try:
        from isaacsim.sensors.camera import Camera
    except ImportError:  # Isaac Sim <= 4.2
        from omni.isaac.sensor import Camera

    handles.camera_prim_path = handles.prim_path + "/chassis/nav_camera"
    camera = Camera(
        prim_path=handles.camera_prim_path,
        translation=np.array(translation),
        resolution=resolution,
    )
    camera.initialize()
    camera.add_distance_to_image_plane_to_frame()  # 深度通道
    handles.extra["camera"] = camera
    return camera


def read_camera(camera):
    """取一帧 (rgb uint8 HxWx3, depth float32 HxW)。

    用 get_current_frame() 而不是 get_rgba()/get_depth()：
    后者在 4.5 的 Camera 上有兼容性问题（实测报 'bool' object is not callable）。
    首几帧渲染管线未就绪时返回 (None, None)，调用方跳过即可。
    """
    frame = camera.get_current_frame()
    rgb = frame.get("rgba")
    if rgb is None:
        rgb = frame.get("rgb")
    depth = frame.get("distance_to_image_plane")
    if depth is None:
        depth = frame.get("depth")
    rgb = np.asarray(rgb)
    depth = np.asarray(depth)
    if rgb.size == 0 or depth.size == 0:
        return None, None
    return rgb[..., :3].astype(np.uint8), depth.astype(np.float32)


def apply_cmd_vel(handles: JetBotHandles, linear: float, angular: float) -> None:
    """(v, w) -> 左右轮关节速度，写入机器人。"""
    linear = float(np.clip(linear, -MAX_LINEAR_VEL, MAX_LINEAR_VEL))
    angular = float(np.clip(angular, -MAX_ANGULAR_VEL, MAX_ANGULAR_VEL))
    action = handles.controller.forward(command=[linear, angular])
    handles.robot.apply_wheel_actions(action)


def get_base_state(handles: JetBotHandles):
    """返回 (position xyz, quat wxyz, lin_vel, ang_vel)。odom 发布用。"""
    pos, quat = handles.robot.get_world_pose()
    lin = handles.robot.get_linear_velocity()
    ang = handles.robot.get_angular_velocity()
    return pos, quat, lin, ang
