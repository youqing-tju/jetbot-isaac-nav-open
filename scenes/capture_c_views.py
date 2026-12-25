#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Render candidate C views off-screen (no window).

Generate two images in docs/img/:
  c_office_top.png     three-quarter overhead view without ceiling
  c_office_inside.png  interior eye-level view

Run with same environment variables as launcher for MDL resolution::

    source /opt/ros/humble/setup.bash
    export MDL_SYSTEM_PATH=...
    XDG_DATA_HOME=... XDG_CACHE_HOME=... \
      /opt/jetbot/isaacsim/isaac-sim.sh --no-window \
      --exec scenes/capture_c_views.py
"""
from __future__ import annotations

import asyncio
import glob
import os
import shutil

import omni.kit.app
import omni.usd
from pxr import Gf, UsdGeom

REPO = '/home/admin/jetbot-isaac-nav'
SCENE = os.environ.get('C_SCENE', os.path.join(REPO, 'scenes', 'c_office_lite.usd'))
OUT = os.path.join(REPO, 'docs', 'img')
CEILING = '/World/GRScenes/Meshes/Base/ceiling'


def _make_camera(stage, path, eye, target, focal=20.0):
    cam = UsdGeom.Camera.Define(stage, path)
    cam.CreateFocalLengthAttr(focal)
    cam.CreateHorizontalApertureAttr(20.955)
    cam.CreateVerticalApertureAttr(11.787)
    cam.CreateClippingRangeAttr(Gf.Vec2f(0.05, 1000.0))
    view = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*target), Gf.Vec3d(0, 0, 1))
    x = UsdGeom.Xformable(cam)
    x.ClearXformOpOrder()
    x.AddTransformOp().Set(view.GetInverse())
    return cam


async def main():
    import omni.replicator.core as rep

    app = omni.kit.app.get_app()
    for _ in range(20):
        await app.next_update_async()
    ctx = omni.usd.get_context()
    ok, err = await ctx.open_stage_async(SCENE)
    print(f'VIS_OPEN={ok} err={err}', flush=True)
    for _ in range(60):
        await app.next_update_async()
    stage = ctx.get_stage()

    # Hide ceiling for overhead interior view (affects this render only)
    pass  # Preserve original scene lighting

    os.makedirs(OUT, exist_ok=True)
    views = {
        'c_view_route': ((4.20, -17.60, 1.90), (0.70, -7.00, 0.70), 20.0),
    }
    writers = {}
    for name, (eye, target, focal) in views.items():
        cam = _make_camera(stage, f'/World/vis_cam_{name}', eye, target, focal)
        rp = rep.create.render_product(str(cam.GetPath()), (1280, 720))
        wdir = os.path.join('/tmp', f'vis_{name}')
        shutil.rmtree(wdir, ignore_errors=True)
        os.makedirs(wdir, exist_ok=True)
        writer = rep.WriterRegistry.get('BasicWriter')
        writer.initialize(output_dir=wdir, rgb=True)
        writer.attach([rp])
        writers[name] = (writer, wdir, rp)

    await rep.orchestrator.step_async()
    for _ in range(3):
        await app.next_update_async()
    await rep.orchestrator.step_async()

    for name, (writer, wdir, rp) in writers.items():
        files = sorted(glob.glob(os.path.join(wdir, '*.png')))
        print(f'VIS {name}: {len(files)} png', flush=True)
        if files:
            shutil.copyfile(files[-1], os.path.join(OUT, name + '.png'))
            print(f'VIS_WROTE {OUT}/{name}.png', flush=True)
    # Synchronize rendering result once
    for _ in range(2):
        await app.next_update_async()
    print('VIS_DONE', flush=True)
    os._exit(0)


asyncio.ensure_future(main())
