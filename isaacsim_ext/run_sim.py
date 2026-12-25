"""Main simulation entry point: scene + JetBot + sensors + ROS2 bridge.

Usage (cloud computer, bundled Isaac Sim 4.5 Python, source ROS2 first for rclpy):
    source /opt/ros/humble/setup.bash
    /home/admin/isaacsim/python.sh isaacsim_ext/run_sim.py --scene room
    /home/admin/isaacsim/python.sh isaacsim_ext/run_sim.py --scene factory --headless
"""

import argparse
import sys
import time
from pathlib import Path


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--scene", default="room", choices=["room", "factory"])
    p.add_argument("--headless", action="store_true", help="Run without rendering window (training/server)")
    p.add_argument("--no-camera", action="store_true", help="Publish LiDAR/odometry only to save bandwidth")
    p.add_argument("--physics-dt", type=float, default=1.0 / 60.0)
    return p.parse_args()


def main():
    args = parse_args()

    # Create SimulationApp before any omni/isaacsim import.
    from isaacsim import SimulationApp

    simulation_app = SimulationApp({"headless": args.headless})

    # This approach uses system ROS2 rclpy (source /opt/ros/humble before launch).
    # Do not load isaacsim.ros2.bridge: importing both internal and system ROS2 libraries
    # causes typesupport conflicts and exit segfaults (observed on 4.5).

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from isaacsim.core.api import World

    from jetbot import (
        add_camera,
        add_lidar,
        apply_cmd_vel,
        get_base_state,
        read_camera,
        read_lidar,
        spawn_jetbot,
    )
    from ros2_io import create_bridge
    from scenes import build_scene, update_dynamic_obstacles

    world = World(stage_units_in_meters=1.0, physics_dt=args.physics_dt)
    world.scene.add_default_ground_plane()
    spec = build_scene(world, args.scene)
    handles = spawn_jetbot(world, position=(*spec.start_xy, 0.0))
    add_lidar(handles)
    camera = None if args.no_camera else add_camera(handles)
    world.reset()

    bridge = create_bridge(publish_camera=camera is not None)

    import rclpy

    t = 0.0
    last_pub_t = -1.0
    wall0 = time.perf_counter()
    print(f"[run_sim] Scene {args.scene} ready; starting simulation loop", flush=True)
    while simulation_app.is_running():
        world.step(render=not args.headless)
        if not world.is_playing():
            continue
        t += args.physics_dt

        # Publish at 20 Hz simulation time; headless physics runs much faster than real time.
        # Throttle by wall time to RTF 1.0, otherwise Nav2/SLAM time windows become inconsistent.
        if t - last_pub_t >= 0.05:
            last_pub_t = t
            bridge.publish_scan(read_lidar(handles))
            bridge.publish_odometry(*get_base_state(handles))
            if camera is not None and int(t * 10) != int((t - 0.05) * 10):  # Camera 10 Hz
                rgb, depth = read_camera(camera)
                if rgb is not None:
                    bridge.publish_camera(rgb, depth)

        update_dynamic_obstacles(spec, t)
        linear, angular = bridge.cmd_vel
        apply_cmd_vel(handles, linear, angular)
        rclpy.spin_once(bridge, timeout_sec=0.0)

        # Real-time throttling: wait when simulation time advances faster than wall time.
        wall_elapsed = time.perf_counter() - wall0
        if t > wall_elapsed:
            time.sleep(min(t - wall_elapsed, 0.05))

    simulation_app.close()


if __name__ == "__main__":
    main()
