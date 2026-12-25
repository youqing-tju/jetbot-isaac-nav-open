"""JetBot assembly: USD loading, differential-drive kinematics, sensor attachment and reading.

Runtime: Isaac Sim bundled python.sh (Python 3.11).
Extension paths changed between Isaac Sim 4.5 and 5.x; critical imports support both versions.
If imports fail on a different cloud image, adjust these first.
"""

from dataclasses import dataclass, field

import numpy as np

# Candidate JetBot USD asset paths. The first is local to the cloud image (fast, no external network);
# later paths use official NVIDIA remote assets as fallbacks. Update when the image changes.
JETBOT_USD_CANDIDATES = [
    "/home/admin/isaacsim_assets/Assets/Isaac/4.5/Isaac/Robots/Jetbot/jetbot.usd",
    "https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/5.0/Isaac/Robots/Jetbot/jetbot.usd",
    "https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/4.5/Isaac/Robots/Jetbot/jetbot.usd",
]

# Differential-drive kinematics (m). Values based on typical JetBot configuration.
# On first deployment, measure lateral wheel-joint spacing on stage and calibrate WHEEL_BASE.
WHEEL_RADIUS = 0.03
WHEEL_BASE = 0.1125
MAX_LINEAR_VEL = 0.26   # m/s, measured maximum speed approximately 0.3
MAX_ANGULAR_VEL = 2.0   # rad/s

# LiDAR parameters: 360 beams / 1 degree resolution / 8 m range; matches common ROS2 configuration.
LIDAR_NUM_BEAMS = 360
LIDAR_MIN_RANGE = 0.12
LIDAR_MAX_RANGE = 8.0

try:
    from isaacsim.robot.wheeled_robots.robots import WheeledRobot
    from isaacsim.robot.wheeled_robots.controllers.differential_controller import (
        DifferentialController,
    )
except ImportError:  # Legacy namespace for Isaac Sim <= 4.2
    from omni.isaac.wheeled_robots.robots import WheeledRobot
    from omni.isaac.wheeled_robots.controllers.differential_controller import (
        DifferentialController,
    )


@dataclass
class JetBotHandles:
    """Robot handles held by run_sim / env."""

    robot: object                      # WheeledRobot
    controller: object                 # DifferentialController
    prim_path: str = "/World/JetBot"
    lidar_prim_path: str = "/World/JetBot/chassis/lidar"
    camera_prim_path: str = "/World/JetBot/chassis/rgb_camera"
    extra: dict = field(default_factory=dict)


def spawn_jetbot(world, position=(0.0, 0.0, 0.0), prim_path="/World/JetBot") -> JetBotHandles:
    """Load JetBot USD into the stage and register as WheeledRobot."""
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
        except Exception as exc:  # Try the next candidate if the asset path fails
            last_err = exc
    if robot is None:
        raise RuntimeError(f"All candidate JetBot USD paths failed; last error: {last_err}")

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
    """Mount a 2D LiDAR (range_sensor physical LiDAR) above the chassis.

    Height z=0.30 was measured: the jetbot.usd antenna reaches z=0.258 and its convex
    collision hull includes the antenna, so scanning below 0.258 causes self-occlusion in all directions;
    the costmap then marks the robot as a lethal obstacle and DWB finds no valid trajectory (observed).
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
        # Measured semantics: parameter is inversely related to beam density; 1.0 produces 720 points.
        # Pass 2.0 for 360 points. Downstream ROS2 and RL binning adapt to point count.
        horizontal_resolution=horizontal_resolution,
        # Must use a single ring: vertical_fov > 0 generates upper/lower rings interleaved (720 points),
        # with the lower ring hitting the chassis at min_range and disrupting angle mapping (observed).
        vertical_fov=0.0,
        vertical_resolution=1.0,
        rotation_rate=0.0,
        high_lod=True,
        yaw_offset=0.0,
        enable_semantics=False,
    )
    if not ok:
        raise RuntimeError("RangeSensorCreateLidar failed")
    from pxr import Gf

    # Two details:
    # 1. Command returns a Lidar sensor object rather than Usd.Prim; retrieve prim from stage by path.
    # 2. The generated prim already has xformOp:translate; update the property directly
    #    (AddTranslateOp fails with "already exists in xformOpOrder").
    import omni.usd

    lidar_prim_path = handles.prim_path + "/chassis/lidar"
    prim = omni.usd.get_context().get_stage().GetPrimAtPath(lidar_prim_path)
    prim.GetAttribute("xformOp:translate").Set(Gf.Vec3d(*translation))
    handles.lidar_prim_path = lidar_prim_path


def read_lidar(handles: JetBotHandles) -> np.ndarray:
    """Read current-frame LiDAR distances (m).

    Beam 0 of raw PhysX LiDAR points along -x (rear) with counterclockwise ordering
    (verified against room geometry using scripts/scan_align_probe.sh, error 0.09 m).
    Roll by 180 degrees here to enforce the usual beam 0 along +x convention for all downstream users.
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
    """Attach RGB-D camera. Return Camera object (get_rgba / get_depth).

    jetbot.usd already has chassis/rgb_camera scope with its own camera.
    Using the same path yields "prim path does not correspond to a Camera prim",
    so the navigation camera uses an independent nav_camera path.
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
    camera.add_distance_to_image_plane_to_frame()  # Depth channel
    handles.extra["camera"] = camera
    return camera


def read_camera(camera):
    """Get one frame (rgb uint8 HxWx3, depth float32 HxW).

    Use get_current_frame() instead of get_rgba()/get_depth():
    the latter has compatibility issues on the 4.5 Camera (observed 'bool' object is not callable).
    Return (None, None) when the rendering pipeline is not ready in early frames; callers can skip.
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
    """Convert (v, w) into left/right wheel joint velocities and write them to the robot."""
    linear = float(np.clip(linear, -MAX_LINEAR_VEL, MAX_LINEAR_VEL))
    angular = float(np.clip(angular, -MAX_ANGULAR_VEL, MAX_ANGULAR_VEL))
    action = handles.controller.forward(command=[linear, angular])
    handles.robot.apply_wheel_actions(action)


def get_base_state(handles: JetBotHandles):
    """Return (position xyz, quat wxyz, lin_vel, ang_vel) for odom publication."""
    pos, quat = handles.robot.get_world_pose()
    lin = handles.robot.get_linear_velocity()
    ang = handles.robot.get_angular_velocity()
    return pos, quat, lin, ang
