"""Isaac Sim scene, wheel control, physics time, and contact feedback for Office."""

import math
import time

import numpy as np
import omni.graph.core as og
import omni.physx
from omni.isaac.dynamic_control import _dynamic_control
from pxr import Gf, PhysxSchema, PhysicsSchemaTools, Usd, UsdGeom, UsdPhysics

from office_nav.fusion.contract import ActionContract, SuccessConfig
from rgbd_stage.camera_mount import mount_fusion_camera


WHEEL_NAMES = ("left_wheel_joint", "right_wheel_joint")
BOX_PATH = "/World/FusionStaticObstacle"
ACTION = ActionContract()
SUCCESS = SuccessConfig()


class WheelDrive:
    def __init__(self, robot_path):
        self.dc = _dynamic_control.acquire_dynamic_control_interface()
        self.art = self.dc.get_articulation(robot_path)
        if self.art == _dynamic_control.INVALID_HANDLE:
            raise RuntimeError(f"Missing live JetBot articulation at {robot_path}")
        self.body = self.dc.get_articulation_root_body(self.art)
        self.wheels = [self.dc.find_articulation_dof(self.art, name) for name in WHEEL_NAMES]
        if _dynamic_control.INVALID_HANDLE in self.wheels:
            raise RuntimeError(f"Missing JetBot wheel joints: {WHEEL_NAMES}")
        self.commanded = (0.0, 0.0)

    def command(self, targets):
        self.dc.wake_up_articulation(self.art)
        applied = [
            self.dc.set_dof_velocity_target(joint, target)
            for joint, target in zip(self.wheels, targets, strict=True)
        ]
        if not all(applied):
            raise RuntimeError("Could not set both wheel targets")
        self.commanded = targets

    def read(self):
        pose = self.dc.get_rigid_body_pose(self.body)
        q = pose.r
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        linear = self.dc.get_rigid_body_linear_velocity(self.body)
        angular = self.dc.get_rigid_body_angular_velocity(self.body)
        return {
            "xy": [pose.p.x, pose.p.y],
            "z": pose.p.z,
            "yaw_rad": yaw,
            "linear_mps": math.hypot(linear[0], linear[1]),
            "angular_rad_s": abs(angular[2]),
            "wheel_rad_s": [self.dc.get_dof_velocity(joint) for joint in self.wheels],
            "wheel_target_rad_s": [self.dc.get_dof_velocity_target(joint) for joint in self.wheels],
        }



def set_static_box(stage, obstacle):
    box = UsdGeom.Cube.Get(stage, BOX_PATH)
    if not box:
        box = UsdGeom.Cube.Define(stage, BOX_PATH)
        box.CreateSizeAttr(1.0)
        box.CreateDisplayColorAttr([Gf.Vec3f(0.85, 0.25, 0.08)])
        box.AddTranslateOp()
        box.AddScaleOp()
        UsdPhysics.CollisionAPI.Apply(box.GetPrim())

    translate, scale = box.GetOrderedXformOps()
    if obstacle is None:
        box.MakeInvisible()
        translate.Set(Gf.Vec3d(0.0, 0.0, -5.0))
        scale.Set(Gf.Vec3f(0.1))
    else:
        box.MakeVisible()
        translate.Set(Gf.Vec3d(*obstacle["center"]))
        scale.Set(Gf.Vec3f(*obstacle["size"]))


def prepare_stage(stage, cfg, task):
    if UsdGeom.GetStageMetersPerUnit(stage) != 1.0 or UsdGeom.GetStageUpAxis(stage) != "Z":
        raise ValueError("Expected an Office stage in meters with Z up")
    robot = stage.GetPrimAtPath(cfg["robot"]["prim"])
    if not robot.IsValid():
        raise ValueError(f"Missing robot prim: {cfg['robot']['prim']}")
    wheel_graphs = set()
    for prim in stage.Traverse():
        node_type = prim.GetAttribute("node:type")
        if node_type and str(node_type.Get()).endswith("IsaacArticulationController"):
            wheel_graphs.add(str(prim.GetParent().GetPath()))
    for path in sorted(wheel_graphs):
        graph = og.get_graph_by_path(path)
        if not graph or not graph.is_valid():
            raise RuntimeError(f"Could not resolve legacy wheel graph: {path}")
        graph.set_disabled(True)
        if not graph.is_disabled():
            raise RuntimeError(f"Could not disable legacy wheel graph: {path}")

    with Usd.EditContext(stage, stage.GetSessionLayer()):
        cfg["camera"]["prim"] = mount_fusion_camera(
            stage, cfg["camera"]["prim"], f"{cfg['robot']['prim']}/chassis",
        )
        cart = stage.GetPrimAtPath(cfg["cart"]["prim"])
        if cart.IsValid():
            cart.SetActive(False)
        set_static_box(stage, task.obstacle)
        for prim in Usd.PrimRange(robot):
            if prim.HasAPI(UsdPhysics.RigidBodyAPI):
                PhysxSchema.PhysxContactReportAPI.Apply(prim).CreateThresholdAttr().Set(0.0)
    return sorted(wheel_graphs)


class PhysicsFeedback:
    def __init__(self, robot_path):
        self.robot_path = robot_path + "/"
        self.time_s = 0.0
        self.contacts = set()
        self.ground_contact_seen = False
        self.clock_subscription = omni.physx.get_physx_interface().subscribe_physics_step_events(
            self.on_step
        )
        self.contact_subscription = (
            omni.physx.get_physx_simulation_interface().subscribe_contact_report_events(self.on_contact)
        )

    def on_step(self, dt):
        self.time_s += float(dt)

    def on_contact(self, headers, _data):
        for header in headers:
            if not header.num_contact_data:
                continue
            first = str(PhysicsSchemaTools.intToSdfPath(header.collider0))
            second = str(PhysicsSchemaTools.intToSdfPath(header.collider1))
            if first.startswith(self.robot_path) == second.startswith(self.robot_path):
                continue
            other = second if first.startswith(self.robot_path) else first
            if any(term in other.lower() for term in ("/ground", "/floor", "/plane")):
                self.ground_contact_seen = True
            else:
                self.contacts.add(other)

    async def wait_until(self, app, target_s):
        deadline = time.monotonic() + 30.0
        while self.time_s + 1e-6 < target_s:
            await app.next_update_async()
            if time.monotonic() >= deadline:
                raise TimeoutError("Physics clock did not reach the next control tick")


def box_clearance(xy, obstacle, radius):
    delta = np.abs(np.asarray(xy) - obstacle["center"][:2]) - np.asarray(obstacle["size"][:2]) / 2
    return float(np.linalg.norm(np.maximum(delta, 0.0))) - radius
