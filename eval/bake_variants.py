# -*- coding: utf-8 -*-
"""Bake the obstacle-variant assets for the three-way eval (cloud, no sim boot).

For each obstacle_seed used by eval/episodes.yaml this writes, from ONE shared
deterministic generator (rl2d.spawn.obstacle_boxes_for_seed):

  scenes/variants/factory_nav_seed<N>.usd   -- the SLAM scene + static collider cubes
  factory_slam/maps/factory_map_nav_seed<N>.{pgm,yaml} -- matching nav map

Run with the plain-pxr wrapper (Isaac's USD libraries, system python3):

    /home/admin/factory_slam/run_pxr.sh \
        /home/admin/jetbot-isaac-nav/eval/bake_variants.py --seeds 11 22

The 2D trainer rasterises the same boxes onto the same map, so training, the Isaac
scenes and the Nav2 maps all see identical geometry.
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

SRC_SCENE = '/home/admin/factory_slam/factory_slam_1.usd'
VARIANT_DIR = os.path.join(REPO, 'scenes', 'variants')


def boxes_for_seed(seed):
    from rl2d.factory2d import FactoryMap
    from rl2d import spawn
    from atomlib.constants import MAP_STEM
    fmap = FactoryMap.from_yaml(os.path.join(REPO, MAP_STEM + '.yaml'))
    return spawn.obstacle_boxes_for_seed(seed, fmap)


def bake_usd(seed, boxes):
    from pxr import Sdf, Usd, UsdGeom

    os.makedirs(VARIANT_DIR, exist_ok=True)
    out = os.path.join(VARIANT_DIR, f'factory_nav_seed{seed}.usd')
    shutil.copyfile(SRC_SCENE, out)

    stage = Usd.Stage.Open(out)
    for i, (cx, cy, sx, sy) in enumerate(boxes):
        path = Sdf.Path(f'/World/eval_box_{seed}_{i}')
        cube = UsdGeom.Cube.Define(stage, path)
        cube.GetSizeAttr().Set(1.0)
        xform = UsdGeom.Xformable(cube.GetPrim())
        xform.ClearXformOpOrder()
        xform.AddTranslateOp().Set((float(cx), float(cy), 0.5))
        xform.AddScaleOp().Set((float(sx), float(sy), 1.0))
        try:
            from pxr import UsdPhysics
            UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
        except Exception as exc:  # noqa: BLE001
            print(f'WARNING: UsdPhysics unavailable ({exc}); box {i} is visual-only '
                  '(LiDAR still sees it; eval flags contact via min_scan)')
    stage.GetRootLayer().Save()
    print(f'variant scene: {out}')
    return out


def bake_nav_map(seed, boxes):
    box_arg = ';'.join(f'{cx},{cy},{sx},{sy}' for cx, cy, sx, sy in boxes)
    out = os.path.join(REPO, 'factory_slam', 'maps', f'factory_map_nav_seed{seed}')
    # '--boxes=<value>' (equals form): values start with '-' when a box centre is
    # negative, and argparse would otherwise treat them as option flags (exit 2).
    subprocess.run(
        [sys.executable, os.path.join(REPO, 'factory_slam', 'make_nav_map.py'),
         '--src', os.path.join(REPO, 'factory_slam', 'maps', 'factory_map'),
         '--out', out, f'--boxes={box_arg}'],
        check=True)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--seeds', type=int, nargs='+', default=[11, 22])
    ap.add_argument('--maps-only', action='store_true')
    args = ap.parse_args()

    for seed in args.seeds:
        boxes = boxes_for_seed(seed)
        print(f'seed {seed}: {len(boxes)} boxes: {boxes}')
        bake_nav_map(seed, boxes)
        if not args.maps_only:
            bake_usd(seed, boxes)
    print('PASS: variants baked.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
