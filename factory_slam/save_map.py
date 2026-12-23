#!/usr/bin/env python3
"""Save the live slam_toolbox /map as a standard ROS map (PGM + YAML) plus a review PNG.

The PNG additionally overlays the ground-truth factory layout from the handover document
(walls, racks) and the waypoint lap, so the SLAM result can be checked by eye against the scene.

    python3 save_map.py --name factory_map
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time

import numpy as np
import rclpy
from nav_msgs.msg import OccupancyGrid
from rclpy.qos import DurabilityPolicy, QoSProfile
from rclpy.time import Time
from tf2_ros import Buffer, TransformListener

FACTORY = '/home/admin/factory_slam'
MAP_DIR = os.path.join(FACTORY, 'maps')

# Ground-truth axis-aligned footprints in the map/odom frame (from prepare_scene.py).
TRUTH = {
    'youqiang': (-2.10, -1.90, -3.00, 3.00),
    'zuoqiang': (7.90, 8.10, -3.00, 3.00),
    'qianqiang': (-2.00, 8.00, -3.10, -2.90),
    'houqiang': (-2.00, 8.00, 2.90, 3.10),
    'huojia1': (1.00, 3.00, 1.25, 1.75),
    'huojia2': (4.00, 6.00, -1.25, -0.75),
    'moving_obstacle_1': (2.50, 3.50, 0.12, 0.62),
}
LOOP = [(0.0, -2.2), (7.2, -2.2), (7.2, 2.3), (-1.0, 2.3), (-1.0, 0.0), (0.0, 0.0)]


def metrics(grid):
    data = np.array(grid.data, dtype=np.int16).reshape(grid.info.height, grid.info.width)
    res, ox, oy = grid.info.resolution, grid.info.origin.position.x, grid.info.origin.position.y
    return {
        'resolution': res,
        'origin': [round(ox, 4), round(oy, 4)],
        'width': grid.info.width,
        'height': grid.info.height,
        'extent_m': [round(grid.info.width * res, 3), round(grid.info.height * res, 3)],
        'x_range': [round(ox, 3), round(ox + grid.info.width * res, 3)],
        'y_range': [round(oy, 3), round(oy + grid.info.height * res, 3)],
        'occupied_cells': int((data >= 50).sum()),
        'free_cells': int((data == 0).sum()),
        'unknown_cells': int((data < 0).sum()),
        'stamp': grid.header.stamp.sec + grid.header.stamp.nanosec * 1e-9,
    }


def write_pgm(grid, path):
    """ROS map_saver convention: 0 = occupied, 254 = free, 205 = unknown, top row = max y."""
    data = np.array(grid.data, dtype=np.int16).reshape(grid.info.height, grid.info.width)
    img = np.full(data.shape, 205, dtype=np.uint8)
    img[data == 0] = 254
    img[data >= 50] = 0
    img = np.flipud(img)
    with open(path, 'wb') as fh:
        fh.write(f'P5\n{grid.info.width} {grid.info.height}\n255\n'.encode())
        fh.write(img.tobytes())


def write_yaml(grid, image_name, path):
    with open(path, 'w') as fh:
        fh.write(f'image: {image_name}\n')
        fh.write(f'resolution: {grid.info.resolution}\n')
        fh.write(f'origin: [{grid.info.origin.position.x}, {grid.info.origin.position.y}, 0.0]\n')
        fh.write('negate: 0\noccupied_thresh: 0.65\nfree_thresh: 0.196\nmode: trinary\n')


def map_from_odom(node, buffer):
    """Rigid map <- odom transform published by slam_toolbox (identity when unavailable)."""
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        try:
            t = buffer.lookup_transform('map', 'odom', Time()).transform
            q = t.rotation
            yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
            return (t.translation.x, t.translation.y, yaw), True
        except Exception:
            rclpy.spin_once(node, timeout_sec=.1)
    print('WARN: map->odom unavailable, drawing the ground truth in odom coordinates', flush=True)
    return (0.0, 0.0, 0.0), False


def make_transform(tr):
    x0, y0, yaw = tr
    c, s = math.cos(yaw), math.sin(yaw)

    def convert(x, y):
        return (x0 + c * x - s * y, y0 + s * x + c * y)
    return convert


def write_png(grid, path, scale=6, drive=None, transform=None):
    from PIL import Image, ImageDraw
    to_odom = transform or (lambda x, y: (x, y))
    data = np.array(grid.data, dtype=np.int16).reshape(grid.info.height, grid.info.width)
    res, ox, oy = grid.info.resolution, grid.info.origin.position.x, grid.info.origin.position.y
    rgb = np.full(data.shape + (3,), 70, dtype=np.uint8)          # unknown = dark grey
    rgb[data == 0] = (255, 255, 255)                              # free = white
    rgb[data > 0] = (120, 120, 120)                               # low confidence
    rgb[data >= 50] = (0, 0, 0)                                   # occupied = black
    image = Image.fromarray(np.flipud(rgb), 'RGB').resize(
        (grid.info.width * scale, grid.info.height * scale), Image.NEAREST)
    draw = ImageDraw.Draw(image)

    def to_px(x, y):
        return ((x - ox) / res * scale, image.height - (y - oy) / res * scale)

    for name, (x0, x1, y0, y1) in TRUTH.items():
        corners = [to_odom(x0, y0), to_odom(x1, y0), to_odom(x1, y1), to_odom(x0, y1)]
        poly = [to_px(x, y) for x, y in corners]
        draw.polygon(poly, outline=(230, 40, 40), width=2)
        label = to_px(*to_odom(x0, y1))
        draw.text((label[0] + 3, label[1] + 3), name, fill=(230, 40, 40))

    # The driven trajectory is deliberately NOT drawn here: it is recorded in the odom frame,
    # which is offset and slowly corrected relative to the factory frame.  Use plot_path.py, which
    # places every sample through the map->odom transform that was live when it was recorded.
    origin = to_px(*to_odom(0.0, 0.0))
    draw.line([origin[0] - 12, origin[1], origin[0] + 12, origin[1]], fill=(0, 160, 0), width=3)
    draw.line([origin[0], origin[1] - 12, origin[0], origin[1] + 12], fill=(0, 160, 0), width=3)
    image.save(path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--name', default='factory_map')
    ap.add_argument('--drive', default=os.path.join(FACTORY, 'logs', 'accept_factory_move.json'))
    args = ap.parse_args()

    os.makedirs(MAP_DIR, exist_ok=True)
    rclpy.init()
    node = rclpy.create_node('factory_map_saver')
    buffer = Buffer()
    TransformListener(buffer, node)
    grids = []
    node.create_subscription(OccupancyGrid, '/map', grids.append,
                             QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
    deadline = time.monotonic() + 30
    while not grids and time.monotonic() < deadline:
        rclpy.spin_once(node, timeout_sec=.1)
    if not grids:
        node.destroy_node()
        rclpy.shutdown()
        raise SystemExit('No /map received; is slam_toolbox running?')
    grid = grids[-1]

    pgm = os.path.join(MAP_DIR, f'{args.name}.pgm')
    yaml_path = os.path.join(MAP_DIR, f'{args.name}.yaml')
    png = os.path.join(MAP_DIR, f'{args.name}.png')
    write_pgm(grid, pgm)
    write_yaml(grid, os.path.basename(pgm), yaml_path)
    drive = None
    if os.path.exists(args.drive):
        try:
            with open(args.drive) as fh:
                drive = json.load(fh)
        except Exception:
            drive = None
    # Overlay the ground truth with the map's own alignment (largest connected occupied
    # structure = the wall ring); the map frame has no absolute heading reference.
    import numpy as np
    import verify_map
    data = np.array(grid.data, dtype=np.int16).reshape(grid.info.height, grid.info.width)
    origin = [grid.info.origin.position.x, grid.info.origin.position.y]
    center, angle, outer = verify_map.resolve_alignment(data, grid.info.resolution, origin)
    to_map = lambda x, y: tuple(verify_map.transform_world_to_map([[x, y]], center, angle)[0])
    write_png(grid, png, drive=drive, transform=to_map)

    result = metrics(grid)
    result.update({'pgm': pgm, 'yaml': yaml_path, 'png': png,
                   'world_to_map': {'room_center_in_map': [round(float(v), 3) for v in center],
                                    'world_x_axis_angle_deg': round(math.degrees(angle) % 180.0, 3)},
                   'wall_outline_size_m': [round(float(outer[0]), 3), round(float(outer[1]), 3)]})
    with open(os.path.join(MAP_DIR, f'{args.name}.json'), 'w') as fh:
        json.dump(result, fh, indent=2)
    print(json.dumps(result, indent=2), flush=True)
    node.destroy_node()
    rclpy.shutdown()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
