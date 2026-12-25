"""Parametric scene construction: room and factory corridors.

All geometry uses generated cuboids; coordinates are meters, Z up.
Dynamic obstacles are driven by update_dynamic_obstacles(t), called each run_sim / env frame.
"""

from dataclasses import dataclass, field

import numpy as np

try:
    from isaacsim.core.api.objects import DynamicCuboid, FixedCuboid
except ImportError:  # Isaac Sim <= 4.2
    from omni.isaac.core.objects import DynamicCuboid, FixedCuboid


@dataclass
class SceneSpec:
    """Scene metadata for navigation and benchmark point placement and boundary checks."""

    name: str
    bounds: tuple          # (xmin, xmax, ymin, ymax) traversable region
    start_xy: tuple        # Default spawn point
    goal_xy: tuple         # Default goal point
    dynamic_obstacles: list = field(default_factory=list)  # DynamicCuboid list


def _wall(world, name, center_xy, size_xy, height=2.5):
    """One wall: static cuboid."""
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
    """Four walls enclose the traversable area."""
    w, h = xmax - xmin, ymax - ymin
    cx, cy = (xmin + xmax) / 2, (ymin + ymax) / 2
    _wall(world, "wall_n", (cx, ymax), (w + 2 * thickness, thickness))
    _wall(world, "wall_s", (cx, ymin), (w + 2 * thickness, thickness))
    _wall(world, "wall_e", (xmax, cy), (thickness, h))
    _wall(world, "wall_w", (xmin, cy), (thickness, h))


def build_room(world, n_static_obstacles=6) -> SceneSpec:
    """6 m x 6 m room with randomly placed static obstacles (relocated by caller/domain randomization)."""
    xmin, xmax, ymin, ymax = -3.0, 3.0, -3.0, 3.0
    _enclosure(world, xmin, xmax, ymin, ymax)
    for i in range(n_static_obstacles):
        _box(world, f"obs_{i}", (0.0, 0.0), size=0.4)  # Place again on reset
    return SceneSpec(
        name="room",
        bounds=(xmin + 0.4, xmax - 0.4, ymin + 0.4, ymax - 0.4),
        # Spawn 1.5 m from walls to avoid getting stuck spinning in overlapping corner inflation regions.
        start_xy=(-1.5, -1.5),
        goal_xy=(2.2, 2.2),
    )


def build_factory(world) -> SceneSpec:
    """Factory corridor: 12 m x 8 m, two rows of shelving flank the main aisle and two moving obstacles."""
    xmin, xmax, ymin, ymax = -6.0, 6.0, -4.0, 4.0
    _enclosure(world, xmin, xmax, ymin, ymax)
    # Two rows of shelves (3 segments each) with 2 m main aisle
    for row_y, tag in ((1.6, "n"), (-1.6, "s")):
        for i, x in enumerate((-3.5, 0.0, 3.5)):
            _wall(world, f"shelf_{tag}_{i}", (x, row_y), (2.6, 0.8), height=1.8)
    # Static objects in aisle
    _box(world, "crate_0", (-1.5, 0.3), size=0.5)
    _box(world, "crate_1", (2.0, -0.4), size=0.5)
    # Dynamic obstacles: back and forth along main aisle ("worker/AGV")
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
    # Dynamic obstacle motion parameters: (x amplitude center, y, amplitude, frequency, phase)
    spec.motion = [(-4.0, 0.0, 3.0, 0.25, 0.0), (4.0, 0.0, 3.0, 0.2, np.pi)]
    return spec


def update_dynamic_obstacles(spec: SceneSpec, t: float) -> None:
    """Move dynamic obstacles on sinusoidal trajectories, called each run_sim physics frame."""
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
    raise ValueError(f"Unknown scene: {name} (choose room / factory)")
