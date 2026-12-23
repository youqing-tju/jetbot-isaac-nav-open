"""仿真主入口：场景 + JetBot + 传感器 + ROS2 桥。

用法（云电脑，镜像 Isaac Sim 4.5 自带 python，先 source ROS2 以获得 rclpy）:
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
    p.add_argument("--headless", action="store_true", help="不开渲染窗口（训练/服务器用）")
    p.add_argument("--no-camera", action="store_true", help="只发激光/里程计，省带宽")
    p.add_argument("--physics-dt", type=float, default=1.0 / 60.0)
    return p.parse_args()


def main():
    args = parse_args()

    # SimulationApp 必须在任何 omni/isaacsim import 之前创建
    from isaacsim import SimulationApp

    simulation_app = SimulationApp({"headless": args.headless})

    # 本方案用系统 ROS2 的 rclpy（启动前 source /opt/ros/humble），
    # 刻意【不】加载 isaacsim.ros2.bridge 扩展——内部 ROS2 库和系统库同时加载
    # 会导致 typesupport 冲突，退出时 segfault（4.5 实测）。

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
    print(f"[run_sim] 场景 {args.scene} 就绪，开始仿真循环", flush=True)
    while simulation_app.is_running():
        world.step(render=not args.headless)
        if not world.is_playing():
            continue
        t += args.physics_dt

        # 按仿真时间 20Hz 发布；headless 下物理步进远快于实时，
        # 用墙钟节流把 RTF 拉回 1.0，否则 Nav2/SLAM 的时间窗口会错乱
        if t - last_pub_t >= 0.05:
            last_pub_t = t
            bridge.publish_scan(read_lidar(handles))
            bridge.publish_odometry(*get_base_state(handles))
            if camera is not None and int(t * 10) != int((t - 0.05) * 10):  # 相机 10Hz
                rgb, depth = read_camera(camera)
                if rgb is not None:
                    bridge.publish_camera(rgb, depth)

        update_dynamic_obstacles(spec, t)
        linear, angular = bridge.cmd_vel
        apply_cmd_vel(handles, linear, angular)
        rclpy.spin_once(bridge, timeout_sec=0.0)

        # 实时节流：仿真时间跑得比墙钟快就等一会儿
        wall_elapsed = time.perf_counter() - wall0
        if t > wall_elapsed:
            time.sleep(min(t - wall_elapsed, 0.05))

    simulation_app.close()


if __name__ == "__main__":
    main()
