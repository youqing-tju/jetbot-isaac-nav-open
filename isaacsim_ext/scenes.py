"""参数化场景构建：房间（room）与工厂通道（factory）。

所有几何都是代码生成的 cuboid，坐标单位米，Z 向上。
动态障碍由 update_dynamic_obstacles(t) 驱动，run_sim / env 每帧调用。
"""

from dataclasses import dataclass, field

import numpy as np

try:
    from isaacsim.core.api.objects import DynamicCuboid, FixedCuboid
except ImportError:  # Isaac Sim <= 4.2
    from omni.isaac.core.objects import DynamicCuboid, FixedCuboid


@dataclass
class SceneSpec:
    """场景元信息：导航/benchmark 用来布点和判定边界。"""

    name: str
    bounds: tuple          # (xmin, xmax, ymin, ymax) 可通行区域
    start_xy: tuple        # 默认出生点
    goal_xy: tuple         # 默认目标点
    dynamic_obstacles: list = field(default_factory=list)  # DynamicCuboid 列表


def _wall(world, name, center_xy, size_xy, height=2.5):
    """一面墙：静态 cuboid。"""
    return world.scene.add(
        FixedCuboid(
            prim_path=f"/World/scene/{name}",
            name=name,
            position=np.array([center_xy[0], center_xy[1], height / 2]),
            scale=np.array([size_xy[0], size_xy[1], height]),
            color=np.array([0.62, 0.62, 0.65]),
        )
    )


def _box(world, name, position, size=0.4, color=(0.85, 0.55, 0.2), dynamic=False):
    cls = DynamicCuboid if dynamic else FixedCuboid
    kwargs = dict(
        prim_path=f"/World/scene/{name}",
        name=name,
        position=np.array([position[0], position[1], size / 2]),
        scale=np.array([size, size, size]),
        color=np.array(color),
    )
    if dynamic:
        kwargs["mass"] = 5.0
    return world.scene.add(cls(**kwargs))


def _enclosure(world, xmin, xmax, ymin, ymax, thickness=0.1):
    """四面围墙圈出可通行区。"""
    w, h = xmax - xmin, ymax - ymin
    cx, cy = (xmin + xmax) / 2, (ymin + ymax) / 2
    _wall(world, "wall_n", (cx, ymax), (w + 2 * thickness, thickness))
    _wall(world, "wall_s", (cx, ymin), (w + 2 * thickness, thickness))
    _wall(world, "wall_e", (xmax, cy), (thickness, h))
    _wall(world, "wall_w", (xmin, cy), (thickness, h))


def build_room(world, n_static_obstacles=6) -> SceneSpec:
    """6m x 6m 单房间，内部随机摆静态障碍（由调用方/域随机化再挪动）。"""
    xmin, xmax, ymin, ymax = -3.0, 3.0, -3.0, 3.0
    _enclosure(world, xmin, xmax, ymin, ymax)
    for i in range(n_static_obstacles):
        _box(world, f"obs_{i}", (0.0, 0.0), size=0.4)  # reset 时重新布点
    return SceneSpec(
        name="room",
        bounds=(xmin + 0.4, xmax - 0.4, ymin + 0.4, ymax - 0.4),
        # 出生点离墙 1.5m：再近会陷进墙角膨胀区（inflation 叠加）打转出不来
        start_xy=(-1.5, -1.5),
        goal_xy=(2.2, 2.2),
    )


def build_factory(world) -> SceneSpec:
    """工厂通道：12m x 8m，两排货架夹出主通道 + 两个往返移动的动态障碍。"""
    xmin, xmax, ymin, ymax = -6.0, 6.0, -4.0, 4.0
    _enclosure(world, xmin, xmax, ymin, ymax)
    # 两排货架（各 3 段），中间留 2m 主通道
    for row_y, tag in ((1.6, "n"), (-1.6, "s")):
        for i, x in enumerate((-3.5, 0.0, 3.5)):
            _wall(world, f"shelf_{tag}_{i}", (x, row_y), (2.6, 0.8), height=1.8)
    # 通道里的静态杂物
    _box(world, "crate_0", (-1.5, 0.3), size=0.5)
    _box(world, "crate_1", (2.0, -0.4), size=0.5)
    # 动态障碍：沿主通道往返（"工人/AGV"）
    dyn = [
        _box(world, "mover_0", (-4.0, 0.0), size=0.45, color=(0.2, 0.5, 0.9), dynamic=True),
        _box(world, "mover_1", (4.0, 0.0), size=0.45, color=(0.2, 0.5, 0.9), dynamic=True),
    ]
    spec = SceneSpec(
        name="factory",
        bounds=(xmin + 0.4, xmax - 0.4, ymin + 0.4, ymax - 0.4),
        start_xy=(-5.2, 0.0),
        goal_xy=(5.2, 0.0),
        dynamic_obstacles=dyn,
    )
    # 动态障碍的运动参数：(x 振幅中心, y, 振幅, 频率, 相位)
    spec.motion = [(-4.0, 0.0, 3.0, 0.25, 0.0), (4.0, 0.0, 3.0, 0.2, np.pi)]
    return spec


def update_dynamic_obstacles(spec: SceneSpec, t: float) -> None:
    """按正弦轨迹移动动态障碍。run_sim 每个物理帧调用。"""
    if not getattr(spec, "motion", None):
        return
    for cuboid, (cx, cy, amp, freq, phase) in zip(spec.dynamic_obstacles, spec.motion):
        x = cx + amp * np.sin(2 * np.pi * freq * t + phase)
        pos, quat = cuboid.get_world_pose()
        cuboid.set_world_pose(position=np.array([x, cy, pos[2]]), orientation=quat)


def build_scene(world, name: str) -> SceneSpec:
    if name == "room":
        return build_room(world)
    if name == "factory":
        return build_factory(world)
    raise ValueError(f"未知场景: {name}（可选 room / factory）")
