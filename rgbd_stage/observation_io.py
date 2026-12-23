#!/usr/bin/env python3
"""Synchronized RGB-D, lidar, robot state, and simulation-time reader."""

from __future__ import annotations

import time

import numpy as np
import omni.kit.app
import omni.replicator.core as rep
from pxr import Gf, Usd, UsdPhysics, UsdGeom

from rgbd_stage.scene_config import REPO  # noqa: F401 - installs import paths
from rgb_stage.observation_io import ObservationIO as RGBObservationIO
from rgb_stage.scene_control import set_robot_pose


def _as_depth_array(data, width, height):
    raw = data.get("data") if isinstance(data, dict) else data
    if raw is None:
        raise RuntimeError("Depth annotator returned no data")
    array = np.asarray(raw)
    if array.size != width * height:
        raise RuntimeError(
            f"Depth/RGB size mismatch: depth has {array.size} values, expected {width * height}"
        )
    return array.reshape(height, width, 1).astype(np.float32, copy=True)


def _dynamic_control():
    try:
        from omni.isaac.dynamic_control import _dynamic_control as api

        return api.acquire_dynamic_control_interface(), api.INVALID_HANDLE
    except Exception:
        return None, None


def zero_robot_dynamics(stage, cfg):
    """Reset pose, rigid-body velocities, and every DOF velocity target."""
    import math

    from omni.isaac.dynamic_control import _dynamic_control as api

    pose = set_robot_pose(stage, cfg)
    for prim in Usd.PrimRange(stage.GetPrimAtPath(cfg["robot"]["prim"])):
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            for name in ("physics:velocity", "physics:angularVelocity"):
                attr = prim.GetAttribute(name)
                if attr:
                    attr.Set(Gf.Vec3f(0.0))
    report = {
        "pose": pose,
        "articulation_reset": False,
        "wheel_targets_zero": False,
        "dof_count": 0,
    }
    dc, invalid = _dynamic_control()
    if dc is None:
        return report
    art = dc.get_articulation(cfg["robot"]["prim"])
    if art == invalid:
        return report
    body = dc.get_articulation_root_body(art)
    root_pose = api.Transform()
    yaw = math.radians(float(cfg["robot"]["yaw_deg"]))
    root_pose.p = (
        float(cfg["robot"]["start_xy"][0]),
        float(cfg["robot"]["start_xy"][1]),
        float(cfg["robot"]["physics_root_z"]),
    )
    root_pose.r = (0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2))
    dc.set_rigid_body_pose(body, root_pose)
    dc.set_rigid_body_linear_velocity(body, (0.0, 0.0, 0.0))
    dc.set_rigid_body_angular_velocity(body, (0.0, 0.0, 0.0))
    dof_count = int(dc.get_articulation_dof_count(art))
    dof_state = dc.get_articulation_dof_states(art, api.STATE_VEL)
    dof_state["vel"] = [0.0] * dof_count
    dc.set_articulation_dof_states(art, dof_state, api.STATE_VEL)
    dc.set_articulation_dof_velocity_targets(art, [0.0] * dof_count)
    dc.wake_up_articulation(art)
    report.update(
        articulation_reset=True,
        wheel_targets_zero=False,
        dof_count=dof_count,
        wheel_targets=[0.0] * dof_count,
    )
    report["dynamics_after_reset"] = robot_dynamics(cfg)
    reset_dynamics = report["dynamics_after_reset"]
    report["wheel_targets_zero"] = bool(
        reset_dynamics["wheel_targets_rad_s"] is not None
        and all(abs(value) <= 1e-6 for value in reset_dynamics["wheel_targets_rad_s"])
    )
    report["wheel_velocity_zero"] = bool(
        reset_dynamics["wheel_rad_s"] is not None
        and all(abs(value) <= 1e-6 for value in reset_dynamics["wheel_rad_s"])
    )
    return report


def robot_dynamics(cfg):
    """Read actual root speeds and wheel speeds when the articulation is live."""
    from omni.isaac.dynamic_control import _dynamic_control as api

    result = {
        "linear_mps": None,
        "angular_rad_s": None,
        "wheel_rad_s": None,
        "root_velocity_zero": False,
    }
    dc, invalid = _dynamic_control()
    if dc is None:
        return result
    art = dc.get_articulation(cfg["robot"]["prim"])
    if art == invalid:
        return result
    body = dc.get_articulation_root_body(art)
    root_pose = dc.get_rigid_body_pose(body)
    linear = np.asarray(dc.get_rigid_body_linear_velocity(body), dtype=float)
    angular = np.asarray(dc.get_rigid_body_angular_velocity(body), dtype=float)
    wheel_targets = []
    wheels = []
    for index in range(int(dc.get_articulation_dof_count(art))):
        dof = dc.get_articulation_dof(art, index)
        wheels.append(float(dc.get_dof_velocity(dof)))
        wheel_targets.append(float(dc.get_dof_velocity_target(dof)))
    result.update(
        linear_mps=linear.tolist(),
        angular_rad_s=angular.tolist(),
        root_body_path=str(dc.get_rigid_body_path(body)),
        root_pose_xyz=[root_pose.p.x, root_pose.p.y, root_pose.p.z],
        root_quat_xyzw=[root_pose.r.x, root_pose.r.y, root_pose.r.z, root_pose.r.w],
        wheel_rad_s=wheels,
        wheel_targets_rad_s=wheel_targets,
        root_velocity_zero=bool(
            np.linalg.norm(linear) <= 0.01 and np.linalg.norm(angular) <= 0.02
        ),
    )
    return result


class RgbdObservationIO(RGBObservationIO):
    """Attach RGB and distance-to-plane depth to one render product."""

    def __init__(self, stage, cfg):
        super().__init__(stage, cfg)
        self.ann_depth = None
        self.frame_index = 0
        self.last_read_duration_ms = None

    async def init(self, *, include_rgb=True):
        await super().init(include_rgb=include_rgb)
        name = self.cfg["depth"]["annotator"]
        if name != "distance_to_image_plane":
            raise ValueError(f"Unsupported depth annotator: {name}")
        self.ann_depth = rep.AnnotatorRegistry.get_annotator(name)
        self.ann_depth.attach([self.rp_cam])
        app = omni.kit.app.get_app()
        for _ in range(3):
            await app.next_update_async()
        return self

    def read_depth(self):
        return _as_depth_array(self.ann_depth.get_data(), self.width, self.height)

    def read_policy_sync(self):
        depth = self.read_depth()
        points, _ = self.read_lidar()
        if self._first:
            valid = np.count_nonzero((depth >= 0.05) & (depth <= 12.0))
            print(f"POLICY_SENSORS_FIRST depth={depth.shape} valid={valid} lidar={points.shape}", flush=True)
            self._first = False
        return {"depth": depth, "lidar": points}

    def read_sync(self):
        started = time.perf_counter()
        obs = super().read_sync()
        obs["depth"] = self.read_depth()
        self.frame_index += 1
        self.last_read_duration_ms = (time.perf_counter() - started) * 1000.0
        obs.update(
            frame_index=self.frame_index,
            read_duration_ms=self.last_read_duration_ms,
            depth_meta={
                "annotator": self.cfg["depth"]["annotator"],
                "dtype": "float32",
                "units": "m",
                "frame_index": self.frame_index,
            },
        )
        return obs
