"""Simulation stepping microbenchmark to measure individual physics/LiDAR/rendering costs.

Usage (headless):
    /home/admin/isaacsim/python.sh isaacsim_ext/bench_sim.py                 # baseline
    /home/admin/isaacsim/python.sh isaacsim_ext/bench_sim.py --no-lidar      # without LiDAR
    /home/admin/isaacsim/python.sh isaacsim_ext/bench_sim.py --gpu-physics   # PhysX on GPU
    /home/admin/isaacsim/python.sh isaacsim_ext/bench_sim.py --beams 360     # half LiDAR beams
"""

import argparse
import sys
import time
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("--no-lidar", action="store_true")
p.add_argument("--gpu-physics", action="store_true")
p.add_argument("--resolution", type=float, default=1.0,
               help="LiDAR horizontal_resolution: 1.0 = 720 points, 2.0 = 360 points")
p.add_argument("--dt", type=float, default=1.0 / 30.0, help="Physics time step")
p.add_argument("--steps", type=int, default=900)
args = p.parse_args()

from isaacsim import SimulationApp  # noqa: E402

simulation_app = SimulationApp({"headless": True})

sys.path.insert(0, str(Path(__file__).resolve().parent))
from isaacsim.core.api import World  # noqa: E402

import jetbot  # noqa: E402
from jetbot import add_lidar, apply_cmd_vel, read_lidar, spawn_jetbot  # noqa: E402
from scenes import build_scene  # noqa: E402

world = World(stage_units_in_meters=1.0, physics_dt=args.dt)
world.scene.add_default_ground_plane()

if args.gpu_physics:
    import omni.usd
    from pxr import PhysxSchema

    scene_prim = omni.usd.get_context().get_stage().GetPrimAtPath("/physicsScene")
    api = PhysxSchema.PhysxSceneAPI.Apply(scene_prim)
    api.CreateEnableGPUDynamicsAttr().Set(True)
    api.CreateBroadphaseTypeAttr().Set("GPU")

spec = build_scene(world, "room")
handles = spawn_jetbot(world, position=(*spec.start_xy, 0.0))
if not args.no_lidar:
    add_lidar(handles, horizontal_resolution=args.resolution)
world.reset()

# Warm-up
for _ in range(60):
    world.step(render=False)

t0 = time.perf_counter()
for _ in range(args.steps):
    apply_cmd_vel(handles, 0.2, 0.5)
    world.step(render=False)
    if not args.no_lidar:
        read_lidar(handles)
elapsed = time.perf_counter() - t0
print(f"BENCH steps={args.steps} wall={elapsed:.2f}s rate={args.steps/elapsed:.0f} steps/s "
      f"({args.steps/elapsed*30:.0f}x real-time)", flush=True)

simulation_app.close()
