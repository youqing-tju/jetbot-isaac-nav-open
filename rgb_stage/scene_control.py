#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Shared RGB scene control: robot pose reset, cart state machine, ROS camera graph, physics settling.

Reused by boot_scene.py / reset_scene.py / read_observation.py to avoid duplicated logic.
"""
from __future__ import annotations

import math
import os
import json

import omni.kit.app
import omni.timeline
import omni.usd
from pxr import Gf, Usd, UsdGeom

REPO = os.environ.get('JETBOT_REPO', '/home/admin/jetbot-isaac-nav')
SCENE = os.environ.get('JETBOT_RGB_SCENE', os.path.join(REPO, 'scene', 'c_office_rgb_v1.usd'))
CFG_PATH = os.path.join(REPO, 'rgb_stage', 'scene_rgb_config.json')
ROBOT = '/World/jetbot'
CART = '/World/moving_obstacle_1'
CAMERA = '/World/jetbot/front_rgb'
LIDAR = '/World/jetbot/chassis/lidar/RPLIDAR_S2E'
W, H = 640, 480
CAM_FRAME = 'camera_optical_frame'


def load_config():
    with open(CFG_PATH) as fh:
        return json.load(fh)


def set_robot_pose(stage, cfg):
    r = cfg['robot']
    prim = stage.GetPrimAtPath(ROBOT)
    x = UsdGeom.Xformable(prim)
    x.ClearXformOpOrder()
    x.AddTranslateOp().Set(Gf.Vec3d(r['start_xy'][0], r['start_xy'][1], r['z']))
    yaw = math.radians(r['yaw_deg'])
    x.AddOrientOp().Set(Gf.Quatf(math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)))
    x.AddScaleOp().Set(Gf.Vec3f(1.0))
    return {'xy': r['start_xy'], 'z': r['z'], 'yaw_deg': r['yaw_deg']}


class CartController:
    """Cart: enter from east -> stop in aisle for stop_s seconds -> drive west -> hide for idle_s seconds -> repeat."""

    def __init__(self, cfg):
        c = cfg['cart']
        self.lane_y = float(c['lane_y'])
        self.start_x = float(c['start_x'])
        self.block_x = float(c['block_x'])
        self.exit_x = float(c['exit_x'])
        self.speed = float(c['speed_mps'])
        self.stop_s = float(c['stop_s'])
        self.idle_s = float(c['idle_s'])
        self.enter_t = max(1e-3, (self.start_x - self.block_x) / self.speed)
        self.exit_t = max(1e-3, (self.block_x - self.exit_x) / self.speed)
        self.cycle = self.enter_t + self.stop_s + self.exit_t + self.idle_s
        self.reset(float(c.get('phase', 0.0)))

    def reset(self, phase=0.0):
        t = (float(phase) % 1.0) * self.cycle
        if t < self.enter_t:
            self.state, self.x, self.timer, self.active = 'enter', self.start_x - self.speed * t, 0.0, True
        elif t < self.enter_t + self.stop_s:
            self.state, self.x, self.timer, self.active = 'stop', self.block_x, t - self.enter_t, True
        elif t < self.enter_t + self.stop_s + self.exit_t:
            self.state = 'exit'
            self.x = self.block_x - self.speed * (t - self.enter_t - self.stop_s)
            self.timer, self.active = 0.0, True
        else:
            self.state, self.x, self.timer, self.active = 'idle', self.exit_x, \
                t - (self.enter_t + self.stop_s + self.exit_t), False
        return self

    def apply(self, stage):
        prim = stage.GetPrimAtPath(CART)
        if not prim.IsValid():
            return
        if prim.IsActive() != self.active:
            prim.SetActive(self.active)
        if not self.active:
            return
        op = next((o for o in UsdGeom.Xformable(prim).GetOrderedXformOps()
                   if o.GetOpType() == UsdGeom.XformOp.TypeTranslate), None)
        if op is not None:
            op.Set(Gf.Vec3d(self.x, self.lane_y, 0.0))

    def step(self, dt):
        if self.state == 'enter':
            self.x -= self.speed * dt
            if self.x <= self.block_x:
                self.x, self.state, self.timer = self.block_x, 'stop', 0.0
        elif self.state == 'stop':
            self.timer += dt
            if self.timer >= self.stop_s:
                self.state = 'exit'
        elif self.state == 'exit':
            self.x -= self.speed * dt
            if self.x <= self.exit_x:
                self.x, self.state, self.timer, self.active = self.exit_x, 'idle', 0.0, False
        elif self.state == 'idle':
            self.timer += dt
            if self.timer >= self.idle_s:
                self.x, self.state, self.timer, self.active = self.start_x, 'enter', 0.0, True
        return self


async def settle(app, frames=90):
    """Physics settling: advance N frames, excluded from task time."""
    for _ in range(int(frames)):
        await app.next_update_async()


def sim_time():
    return float(omni.timeline.get_timeline_interface().get_current_time())


def robot_state(stage):
    prim = stage.GetPrimAtPath(ROBOT)
    t = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    tr = t.ExtractTranslation()
    q = t.ExtractRotation().GetQuat()
    yaw = math.degrees(2 * math.atan2(q.imaginary[2], q.real))
    return {'x': float(tr[0]), 'y': float(tr[1]), 'z': float(tr[2]),
            'yaw_deg': round(yaw, 3),
            'quat_wxyz': [q.real, q.imaginary[0], q.imaginary[1], q.imaginary[2]]}


def create_camera_graph(camera_path=CAMERA, width=W, height=H,
                        rgb_topic='/camera/rgb', info_topic='/camera/camera_info'):
    """Create ROS 2 camera publication graph at runtime: OnPlaybackTick -> RenderProduct -> CameraHelper(rgb/info)."""
    import omni.graph.core as og
    from pxr import Sdf
    keys = og.Controller.Keys
    og.Controller.edit(
        {'graph_path': '/World/ROS_RGB', 'evaluator_name': 'execution'},
        {
            keys.CREATE_NODES: [
                ('Tick', 'omni.graph.action.OnPlaybackTick'),
                ('Context', 'isaacsim.ros2.bridge.ROS2Context'),
                ('RP', 'isaacsim.core.nodes.IsaacCreateRenderProduct'),
                ('RGB', 'isaacsim.ros2.bridge.ROS2CameraHelper'),
                ('Info', 'isaacsim.ros2.bridge.ROS2CameraHelper'),
            ],
            keys.CONNECT: [
                ('Tick.outputs:tick', 'RP.inputs:execIn'),
                ('RP.outputs:execOut', 'RGB.inputs:execIn'),
                ('RP.outputs:execOut', 'Info.inputs:execIn'),
                ('Context.outputs:context', 'RGB.inputs:context'),
                ('Context.outputs:context', 'Info.inputs:context'),
                ('RP.outputs:renderProductPath', 'RGB.inputs:renderProductPath'),
                ('RP.outputs:renderProductPath', 'Info.inputs:renderProductPath'),
            ],
            keys.SET_VALUES: [
                ('RP.inputs:cameraPrim', Sdf.Path(camera_path)),
                ('RP.inputs:width', width),
                ('RP.inputs:height', height),
                ('RGB.inputs:topicName', rgb_topic),
                ('RGB.inputs:frameId', CAM_FRAME),
                ('RGB.inputs:type', 'rgb'),
                ('RGB.inputs:queueSize', 5),
                ('Info.inputs:topicName', info_topic),
                ('Info.inputs:frameId', CAM_FRAME),
                ('Info.inputs:type', 'camera_info'),
                ('Info.inputs:queueSize', 5),
            ],
        },
    )
    print(f'CAMERA_GRAPH: {rgb_topic} {width}x{height} frame={CAM_FRAME}', flush=True)
