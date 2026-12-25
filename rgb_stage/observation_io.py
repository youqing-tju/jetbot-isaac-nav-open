#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Observation library: RGB + LiDAR + robot pose + simulation time.

Use within Isaac Sim process (see read_observation.py example):
    io = ObservationIO(stage, cfg)
    await io.init()
    obs = await io.read()
    obs['rgb']      # (480,640,4) uint8, RGBA
    obs['lidar']    # (N,3) float32, meters, lidar frame
    obs['robot']    # x,y,z,yaw_deg
    obs['sim_time'] # seconds
"""
from __future__ import annotations

import time

import numpy as np
import omni.kit.app
import omni.replicator.core as rep

from scene_control import robot_state, sim_time


def _as_rgb_array(data):
    arr = np.asarray(data['data'] if isinstance(data, dict) else data)
    if arr.ndim == 3 and arr.shape[2] == 4:
        arr = arr[:, :, :3]
    return arr.astype(np.uint8, copy=True)


def _as_lidar(data):
    """Support several RTX LiDAR scan-buffer return formats."""
    if isinstance(data, dict):
        pts = data.get('data')
        if pts is None:
            for k in ('points', 'xyz', 'scan'):
                if k in data:
                    pts = data[k]
                    break
        pts = np.asarray(pts if pts is not None else [], dtype=np.float32)
        if pts.ndim == 2 and pts.shape[1] >= 3:
            pts = pts[:, :3]
        else:
            pts = pts.reshape(-1, 3) if pts.size % 3 == 0 else np.zeros((0, 3), np.float32)
        inten = data.get('intensity')
        inten = np.asarray(inten, dtype=np.float32).reshape(-1) if inten is not None else None
        return pts, inten
    arr = np.asarray(data, dtype=np.float32)
    arr = arr.reshape(-1, 3) if arr.size % 3 == 0 else np.zeros((0, 3), np.float32)
    return arr, None


class ObservationIO:
    def __init__(self, stage, cfg):
        self.stage = stage
        self.cfg = cfg
        cam = cfg['camera']
        lidar = cfg['lidar']
        self.camera_path = cam['prim']
        self.lidar_path = lidar['prim']
        self.width = int(cam['width'])
        self.height = int(cam['height'])
        self.rp_cam = None
        self.rp_lidar = None
        self.ann_rgb = None
        self.ann_lidar = None
        self._first = True

    async def init(self, *, include_rgb=True):
        app = omni.kit.app.get_app()
        self.rp_cam = rep.create.render_product(self.camera_path, (self.width, self.height))
        if include_rgb:
            self.ann_rgb = rep.AnnotatorRegistry.get_annotator('rgb')
            self.ann_rgb.attach([self.rp_cam])
        self.rp_lidar = rep.create.render_product(self.lidar_path, (1, 1))
        self.ann_lidar = rep.AnnotatorRegistry.get_annotator(
            'RtxSensorCpuIsaacCreateRTXLidarScanBuffer')
        self.ann_lidar.attach([self.rp_lidar])
        for _ in range(5):
            await app.next_update_async()
        return self

    def read_lidar(self):
        return _as_lidar(self.ann_lidar.get_data())

    def read_sync(self):
        rgb = _as_rgb_array(self.ann_rgb.get_data())
        pts, inten = self.read_lidar()
        if self._first:
            print(f'OBS_FIRST: rgb={rgb.shape} lidar={pts.shape}', flush=True)
            self._first = False
        return {
            'rgb': rgb,
            'lidar': pts,
            'lidar_intensity': inten,
            'robot': robot_state(self.stage),
            'sim_time': sim_time(),
            'wall_time': time.time(),
            'camera': {'width': self.width, 'height': self.height,
                       'frame_id': self.cfg['camera']['frame_id'],
                       'fx': self.cfg['camera']['intrinsics']['fx'],
                       'fy': self.cfg['camera']['intrinsics']['fy'],
                       'cx': self.cfg['camera']['intrinsics']['cx'],
                       'cy': self.cfg['camera']['intrinsics']['cy']},
            'lidar_meta': {'frame_id': self.cfg['lidar']['frame_id'], 'units': 'm'},
        }

    async def read(self):
        app = omni.kit.app.get_app()
        for _ in range(2):
            await app.next_update_async()
        return self.read_sync()
