"""JetBot 结构体检：打印底盘子树所有 prim 及其包围盒，找自遮挡元凶。

用法: /home/admin/isaacsim/python.sh isaacsim_ext/inspect_jetbot.py
headless 跑，输出打完就退出。
"""

import sys
from pathlib import Path

from isaacsim import SimulationApp

simulation_app = SimulationApp({"headless": True})

sys.path.insert(0, str(Path(__file__).resolve().parent))
from isaacsim.core.api import World  # noqa: E402

from jetbot import add_lidar, read_lidar, spawn_jetbot  # noqa: E402

world = World(stage_units_in_meters=1.0)
world.scene.add_default_ground_plane()
handles = spawn_jetbot(world)
add_lidar(handles)
world.reset()

import numpy as np  # noqa: E402
import omni.usd  # noqa: E402
from pxr import UsdGeom  # noqa: E402

# 雷达 prim 的实际变换与原始数据维度
lidar_prim = omni.usd.get_context().get_stage().GetPrimAtPath(handles.lidar_prim_path)
print(f"=== lidar prim: {handles.lidar_prim_path}", flush=True)
xf = UsdGeom.Xformable(lidar_prim)
print("xformOpOrder:", xf.GetOrderedXformOps(), flush=True)
for op in xf.GetOrderedXformOps():
    print(f"  {op.GetName()} = {op.Get()}", flush=True)

raw = read_lidar(handles)
print(f"lidar raw len={len(raw)} min={raw.min():.3f} max={raw.max():.3f} mean={raw.mean():.3f}", flush=True)

stage = omni.usd.get_context().get_stage()
print("=== JetBot 子树（带几何体的 prim，世界系包围盒）===", flush=True)
for prim in stage.Traverse():
    p = str(prim.GetPath())
    if not p.startswith("/World/JetBot"):
        continue
    if not prim.IsA(UsdGeom.Mesh) and not prim.IsA(UsdGeom.Cube) and not prim.IsA(UsdGeom.Cylinder):
        continue
    try:
        bbox = UsdGeom.Boundable(prim).ComputeWorldBound(0, "default").ComputeAlignedBox()
        mn, mx = bbox.GetMin(), bbox.GetMax()
        print(f"{p}  z:[{mn[2]:.3f},{mx[2]:.3f}] x:[{mn[0]:.3f},{mx[0]:.3f}] y:[{mn[1]:.3f},{mx[1]:.3f}]", flush=True)
    except Exception as exc:
        print(f"{p}  bbox失败: {exc}", flush=True)

print("=== 完成 ===", flush=True)
simulation_app.close()
