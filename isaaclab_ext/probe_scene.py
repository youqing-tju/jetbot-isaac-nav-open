"""Probe Isaac Lab environment construction incrementally to isolate failures.

Usage: /home/admin/isaacsim/python.sh isaaclab_ext/probe_scene.py [--lidar]
"""

import argparse
import sys
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("--lidar", action="store_true")
args = p.parse_args()

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from isaacsim import SimulationApp  # noqa: E402

app = SimulationApp({"headless": True})
print("[probe] app ready", flush=True)

import omni.usd  # noqa: E402

from isaaclab_ext.make_room_mesh import build_room_prim  # noqa: E402

build_room_prim(omni.usd.get_context().get_stage(), 4, 7.0)
print("[probe] Room mesh ready", flush=True)

import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.assets import ArticulationCfg  # noqa: E402
from isaaclab.actuators import ImplicitActuatorCfg  # noqa: E402
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg  # noqa: E402
from isaaclab.utils import configclass  # noqa: E402

from isaaclab_ext.jetbot_nav_env import JETBOT_USD  # noqa: E402


@configclass
class ProbeCfg(InteractiveSceneCfg):
    num_envs = 4
    env_spacing = 7.0

    robot = ArticulationCfg(
        prim_path="/World/envs/env_.*/JetBot",
        spawn=sim_utils.UsdFileCfg(usd_path=JETBOT_USD),
        actuators={
            "wheels": ImplicitActuatorCfg(
                joint_names_expr=["left_wheel_joint", "right_wheel_joint"],
                effort_limit=10.0,
                velocity_limit=100.0,
                stiffness=0.0,
                damping=1.0e4,
            )
        },
    )


# InteractiveScene requires an existing SimulationContext (it reads instance().device internally)
import isaaclab.sim as sim_mod  # noqa: E402

sim = sim_mod.SimulationContext(sim_mod.SimulationCfg(dt=1.0 / 30.0))

if args.lidar:
    from isaaclab.sensors import RayCasterCfg, patterns  # noqa: E402

    ProbeCfg.lidar = RayCasterCfg(
        prim_path="/World/envs/env_.*/JetBot/chassis",
        offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 0.30)),
        attach_yaw_only=True,
        pattern_cfg=patterns.LidarPatternCfg(
            channels=1,
            vertical_fov_range=(0.0, 0.0),
            horizontal_fov_range=(0.0, 360.0),
            horizontal_res=1.0,
        ),
        max_distance=8.0,
        mesh_prim_paths=["/World/Rooms"],
        debug_vis=False,
    )
    print("[probe] LiDAR included in configuration", flush=True)

scene = InteractiveScene(ProbeCfg())
print("[probe] InteractiveScene constructed", flush=True)

sim.reset()
scene.update(dt=sim.get_physics_dt())
print("[probe] sim.reset + scene.update completed", flush=True)

if args.lidar:
    hits = scene["lidar"].data.ray_hits_w
    print(f"[probe] LiDAR hit tensor: {hits.shape}", flush=True)

print("[probe] ALL_OK", flush=True)
app.close()
