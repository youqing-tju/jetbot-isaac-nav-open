#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Self-check: position the robot in the aisle facing the stopped cart and capture RGB to verify visibility of the dynamic obstacle."""
from __future__ import annotations
import asyncio, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import omni.kit.app, omni.timeline, omni.usd
from pxr import Gf, UsdGeom
from scene_control import CartController, load_config
from observation_io import ObservationIO

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'samples', 'cart_view.png')

async def main():
    cfg = load_config(); app = omni.kit.app.get_app(); tl = omni.timeline.get_timeline_interface()
    for _ in range(20): await app.next_update_async()
    ok, err = await omni.usd.get_context().open_stage_async(cfg['scene'])
    if not ok: print('OPEN_FAILED', err, flush=True); os._exit(1)
    for _ in range(60): await app.next_update_async()
    stage = omni.usd.get_context().get_stage()
    p = stage.GetPrimAtPath('/World/jetbot'); x = UsdGeom.Xformable(p); x.ClearXformOpOrder()
    x.AddTranslateOp().Set(Gf.Vec3d(1.11, -12.6, 0.12))
    x.AddOrientOp().Set(Gf.Quatf(0.7071068, 0, 0, 0.7071068))  # yaw 90
    x.AddScaleOp().Set(Gf.Vec3f(1))
    ctrl = CartController(cfg).reset(0.5); ctrl.apply(stage)
    io = ObservationIO(stage, cfg); await io.init()
    tl.play(); t0 = time.time()

    def on_update(event):
        if time.time() - t0 < 1.5: return
        obs = io.read_sync()
        if obs['rgb'].size == 0 or obs['rgb'].ndim < 3 or len(obs['lidar']) == 0:
            return
        try:
            from PIL import Image
            Image.fromarray(obs['rgb'][:, :, :3]).save(OUT)
        except Exception as e:
            print('SAVE_FAILED', e, flush=True)
        print('CART_VIEW_SAVED', OUT, 'lidar', len(obs['lidar']), flush=True)
        os._exit(0)

    globals()['_sub'] = app.get_update_event_stream().create_subscription_to_pop(on_update, name='cart_view')
    print('CART_VIEW_ARMED', flush=True)

asyncio.ensure_future(main())
