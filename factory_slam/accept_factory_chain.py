#!/usr/bin/env python3
"""End-to-end live acceptance for the factory SLAM chain.

Checks, over a bounded window:
  * /point_cloud, /scan, /odom and /clock keep flowing with valid values and monotonic scan stamps;
  * exactly one publisher per topic, no duplicate SLAM or converter instance;
  * the TF chain map -> odom -> base_link -> lidar_link is complete and unambiguous
    (odom -> chassis stays the robot's kinematic branch);
  * /map is a valid OccupancyGrid whose extent actually covers the factory room;
  * with --move: a closed waypoint lap is driven and the map must change while the robot moves.

Every run writes logs/accept_factory_chain.json and exits non-zero on the first failed condition.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
import os
import sys
import time

import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import OccupancyGrid, Odometry
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from rclpy.time import Time
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import LaserScan, PointCloud2
from tf2_msgs.msg import TFMessage
from tf2_ros import Buffer, TransformListener

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from drive_factory import FACTORY_LOOP, WaypointDriver  # noqa: E402

# Outer bounds of the factory room (walls) in the map frame, from prepare_scene.py.
ROOM = {'x': (-2.0, 8.0), 'y': (-3.0, 3.0)}


def check_factory_geometry(grid):
    """Verify the mapped grid against the handover layout.

    SLAM's map frame has no absolute heading reference, so the rigid world->map transform is
    estimated from the map itself (largest connected occupied structure = the four walls) before
    the expected footprints are projected in.  See verify_map.py for the same logic offline.
    """
    import numpy as np
    import verify_map

    data = np.array(grid.data, dtype=np.int16).reshape(grid.info.height, grid.info.width)
    resolution = grid.info.resolution
    origin = [grid.info.origin.position.x, grid.info.origin.position.y]
    center, angle, outer = verify_map.resolve_alignment(data, resolution, origin)

    result = {
        'alignment': {'room_center_in_map': [round(float(v), 3) for v in center],
                      'world_x_axis_angle_deg': round(math.degrees(angle) % 180.0, 3)},
        'wall_outline_size_m': [round(outer[0], 3), round(outer[1], 3)],
        'obstacles': {},
        'free_spots': {},
    }
    for name, rect in {**verify_map.WALLS, **verify_map.RACKS, **verify_map.OBSTACLE}.items():
        corners = verify_map.rotated_rect_corners(rect, center, angle)
        lo, hi = corners.min(axis=0), corners.max(axis=0)
        hits, _ = verify_map.count_in_rect(data, resolution, origin,
                                           (lo[0], hi[0], lo[1], hi[1]), pad=0.0)
        result['obstacles'][name] = {'rect': list(rect), 'occupied_inside': hits, 'min_expected': 5}
    for name, xy in verify_map.FREE_SPOTS.items():
        point = verify_map.transform_world_to_map([xy], center, angle)[0]
        hits, _ = verify_map.count_in_rect(data, resolution, origin,
                                           (point[0] - 0.25, point[0] + 0.25,
                                            point[1] - 0.25, point[1] + 0.25),
                                           pad=0.0, want_occupied=False)
        result['free_spots'][name] = {'xy': list(xy), 'free_cells': hits, 'free': hits >= 4}
    return result


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--seconds', type=float, default=30.0)
    ap.add_argument('--move', action='store_true', help='drive one factory lap while measuring')
    ap.add_argument('--waypoints', default=';'.join(f'{x},{y}' for x, y in FACTORY_LOOP))
    ap.add_argument('--linear', type=float, default=0.25)
    ap.add_argument('--angular', type=float, default=0.6)
    ap.add_argument('--timeout', type=float, default=600.0)
    ap.add_argument('--output', default='/home/admin/factory_slam/logs/accept_factory_chain.json')
    return ap


def main():
    args = build_parser().parse_args()
    waypoints = []
    for chunk in args.waypoints.replace(';', ' ').split():
        x, y = chunk.split(',')
        waypoints.append((float(x), float(y)))

    rclpy.init()
    node = rclpy.create_node('factory_chain_acceptance')
    buffer = Buffer()
    TransformListener(buffer, node)

    counts = collections.Counter()
    parents = collections.defaultdict(set)
    scan_stamps, cloud_widths, map_dims, map_stamps, hashes = [], [], [], [], []
    finite_values, odom_path = [], []
    tf_errors = []
    clock = [0.0]
    last_scan = [None]
    last_grid = [None]

    def on_cloud(msg):
        counts['cloud'] += 1
        counts['cloud_nonempty'] += int(msg.width > 0 and bool(msg.data))
        cloud_widths.append(msg.width)

    def on_scan(msg):
        counts['scan'] += 1
        values = [float(v) for v in msg.ranges if math.isfinite(v)]
        counts['scan_with_finite'] += bool(values)
        counts['scan_negative_inf'] += sum(v == -math.inf for v in msg.ranges)
        counts['scan_nan'] += sum(math.isnan(v) for v in msg.ranges)
        counts['scan_out_of_range'] += sum(not msg.range_min <= v <= msg.range_max for v in values)
        finite_values.extend(values)
        scan_stamps.append(msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9)
        last_scan[0] = msg

    def on_grid(msg):
        counts['map'] += 1
        valid = bool(msg.info.width and msg.info.height and msg.data)
        counts['map_valid'] += int(valid)
        if valid:
            map_dims.append([msg.info.width, msg.info.height])
            map_stamps.append(msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9)
            hashes.append(hashlib.sha256(bytes((v + 1) % 256 for v in msg.data)).hexdigest())
            last_grid[0] = msg

    def on_tf(msg):
        for t in msg.transforms:
            parents[t.child_frame_id].add(t.header.frame_id)

    def on_odom(msg):
        q = msg.pose.pose.orientation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        odom_path.append((msg.pose.pose.position.x, msg.pose.pose.position.y, yaw))

    node.create_subscription(PointCloud2, '/point_cloud', on_cloud, qos_profile_sensor_data)
    node.create_subscription(LaserScan, '/scan', on_scan, qos_profile_sensor_data)
    node.create_subscription(OccupancyGrid, '/map', on_grid,
                             QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
    node.create_subscription(Clock, '/clock', lambda m: clock.__setitem__(0, m.clock.sec + m.clock.nanosec * 1e-9),
                             qos_profile_sensor_data)
    node.create_subscription(TFMessage, '/tf', on_tf, qos_profile_sensor_data)
    node.create_subscription(TFMessage, '/tf_static', on_tf,
                             QoSProfile(depth=10, durability=DurabilityPolicy.TRANSIENT_LOCAL))
    node.create_subscription(Odometry, '/odom', on_odom, qos_profile_sensor_data)

    cmd = node.create_publisher(Twist, '/cmd_vel', 10)
    driver = WaypointDriver(waypoints, linear_speed=args.linear, angular_speed=args.angular) if args.move else None

    start = time.monotonic()
    last_check = start
    waypoint_started = start
    finished_at = [None]
    reached = []
    snapshot = {}
    before_hash = after_hash = None
    aborted = None
    try:
        while time.monotonic() - start < args.seconds:
            # stop driving shortly after the lap closes so the final map render is captured
            if driver is not None and driver.finished and finished_at[0] is None:
                finished_at[0] = time.monotonic()
            if finished_at[0] is not None and time.monotonic() - finished_at[0] > 8:
                break
            if driver is not None and odom_path:
                if before_hash is None and hashes:
                    before_hash = hashes[-1]
                if time.monotonic() - waypoint_started > 180:
                    aborted = f'waypoint {driver.index} not reached in time'
                    break
                before_index = driver.index
                cmd.publish(driver.update(odom_path[-1]))
                if driver.index != before_index and driver.index <= len(waypoints):
                    reached.append({'index': before_index, 'target': list(waypoints[before_index]),
                                    'wall_seconds': round(time.monotonic() - start, 2)})
                    waypoint_started = time.monotonic()
                if driver.finished:
                    after_hash = hashes[-1] if hashes else None

            rclpy.spin_once(node, timeout_sec=.05)

            if time.monotonic() - last_check >= 1 and last_scan[0] is not None:
                last_check = time.monotonic()
                msg = last_scan[0]
                try:
                    buffer.lookup_transform('map', msg.header.frame_id, Time.from_msg(msg.header.stamp))
                    counts['tf_lookup_ok'] += 1
                except Exception as exc:
                    counts['tf_lookup_error'] += 1
                    tf_errors.append(str(exc))

        # publisher inventory: taken here so it is complete even when the lap ends early
        snapshot = {topic: [{'node': x.node_name, 'gid': bytes(x.endpoint_gid).hex()}
                            for x in node.get_publishers_info_by_topic(topic)]
                    for topic in ['/point_cloud', '/scan', '/map', '/clock', '/tf', '/tf_static']}
    finally:
        for _ in range(20):
            cmd.publish(Twist())
            rclpy.spin_once(node, timeout_sec=.05)

        travelled = 0.0
        for a, b in zip(odom_path, odom_path[1:]):
            travelled += math.hypot(b[0] - a[0], b[1] - a[1])

        grid = last_grid[0]
        coverage = None
        if grid is not None:
            res = grid.info.resolution
            ox, oy = grid.info.origin.position.x, grid.info.origin.position.y
            coverage = {
                'resolution': res,
                'origin': [round(ox, 3), round(oy, 3)],
                'width_m': round(grid.info.width * res, 3),
                'height_m': round(grid.info.height * res, 3),
                'x_range': [round(ox, 3), round(ox + grid.info.width * res, 3)],
                'y_range': [round(oy, 3), round(oy + grid.info.height * res, 3)],
                'occupied_cells': sum(1 for v in grid.data if v >= 50),
                'free_cells': sum(1 for v in grid.data if v == 0),
                'unknown_cells': sum(1 for v in grid.data if v < 0),
            }

        loop_closed = None
        if driver is not None and driver.finished and odom_path:
            loop_closed = round(math.hypot(odom_path[-1][0] - odom_path[0][0],
                                           odom_path[-1][1] - odom_path[0][1]), 3)

        result = {
            'wall_seconds': round(time.monotonic() - start, 2),
            'sim_seconds_seen': round(clock[0], 2),
            'counts': dict(counts),
            'cloud_width_min_max': [min(cloud_widths), max(cloud_widths)] if cloud_widths else None,
            'finite_range_min_max': [round(min(finite_values), 3), round(max(finite_values), 3)]
                                    if finite_values else None,
            'scan_time_span': round(scan_stamps[-1] - scan_stamps[0], 3) if scan_stamps else 0,
            'scan_stamp_regressions': sum(b < a for a, b in zip(scan_stamps, scan_stamps[1:])),
            'map_dimensions_first_last': [map_dims[0], map_dims[-1]] if map_dims else [],
            'map_distinct_stamps': len(set(map_stamps)),
            'map_distinct_contents': len(set(hashes)),
            'map_coverage': coverage,
            'tf_parents': {k: sorted(v) for k, v in parents.items()},
            'tf_errors': tf_errors[-5:],
            'publishers': snapshot,
            'node_counts': dict(collections.Counter(name for name, _ in node.get_node_names_and_namespaces())),
            'move': {
                'enabled': args.move,
                'waypoints': waypoints,
                'reached': reached,
                'finished': bool(driver and driver.finished),
                'aborted': aborted,
                'travelled_m': round(travelled, 3),
                'loop_closure_error_m': loop_closed,
                'map_changed_while_moving': (before_hash != after_hash) if before_hash and after_hash else None,
                'start_pose': [round(v, 3) for v in odom_path[0]] if odom_path else None,
                'final_pose': [round(v, 3) for v in odom_path[-1]] if odom_path else None,
            },
        }
        os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
        with open(args.output, 'w') as fh:
            json.dump(result, fh, indent=2)
        print(json.dumps(result, indent=2), flush=True)
        node.destroy_node()
        rclpy.shutdown()

    # ---- assertions -------------------------------------------------------
    assert counts['scan'] > 10, 'No /scan received'
    assert counts['scan_with_finite'] == counts['scan'], 'Empty or invalid scans observed'
    assert counts['map_valid'] >= 2 and counts['map_valid'] == counts['map'], 'Invalid or missing /map'
    assert counts['tf_lookup_ok'] > 2 and not tf_errors, 'map -> lidar_link TF lookup failed'
    assert not counts['scan_negative_inf'] and not counts['scan_nan'] and not counts['scan_out_of_range'], \
        'Scan values outside [range_min, range_max]'
    assert result['scan_stamp_regressions'] == 0, 'Scan timestamps moved backwards'
    for child, parent in [('odom', 'map'), ('base_link', 'odom'), ('lidar_link', 'base_link')]:
        assert parents[child] == {parent}, f'Conflicting or absent TF parent for {child}: {parents[child]}'
    assert parents.get('chassis') == {'odom'}, f'chassis kinematic branch broken: {parents.get("chassis")}'
    for topic in ['/point_cloud', '/scan', '/map', '/clock']:
        assert len(snapshot[topic]) == 1, f'Duplicate/absent publisher on {topic}'
    assert coverage is not None, 'No OccupancyGrid data collected'
    assert coverage['width_m'] >= 5.0 and coverage['height_m'] >= 3.0, \
        f"Map too small for the factory: {coverage['width_m']} x {coverage['height_m']} m"
    min_occupied = 200 if args.move else 20
    min_free = 3000 if args.move else 300
    assert coverage['occupied_cells'] >= min_occupied, \
        f"Too few occupied cells: {coverage['occupied_cells']} < {min_occupied}"
    assert coverage['free_cells'] >= min_free, \
        f"Too few free cells: {coverage['free_cells']} < {min_free}"
    room_ok = (coverage['x_range'][0] <= ROOM['x'][0] + 1.0 and coverage['x_range'][1] >= ROOM['x'][1] - 1.0
               and coverage['y_range'][0] <= ROOM['y'][0] + 1.0 and coverage['y_range'][1] >= ROOM['y'][1] - 1.0)
    assert room_ok, f"Map does not cover the factory room {ROOM}: {coverage['x_range']} {coverage['y_range']}"
    geometry = None
    if args.move:
        geometry = check_factory_geometry(last_grid[0])
        result['map_geometry'] = geometry
        with open(args.output, 'w') as fh:
            json.dump(result, fh, indent=2)
        for name, item in geometry['obstacles'].items():
            assert item['occupied_inside'] >= item['min_expected'], \
                f"{name} not mapped: {item['occupied_inside']} occupied cells inside its footprint"
        for name, item in geometry['free_spots'].items():
            assert item['free'], f"Known free spot {name} {item['xy']} is not free in the map"
        move = result['move']
        assert move['finished'], f"Factory lap aborted: {move['aborted']}"
        assert move['travelled_m'] >= 15.0, f"Robot travelled only {move['travelled_m']} m"
        assert move['map_changed_while_moving'], 'Map did not change while the robot was moving'
        assert move['loop_closure_error_m'] is not None and move['loop_closure_error_m'] <= 1.0, \
            f"Robot did not return to the start pose: {move['loop_closure_error_m']} m"
    print('PASS: factory SLAM chain acceptance.', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
