#!/usr/bin/env python3
"""Bounded waypoint drive used to map the factory with SLAM.

The controller is closed loop on /odom, so it does not depend on the simulation running at real
time.  Every run ends by publishing a zero twist, also after a timeout or Ctrl+C.

Default route: one clockwise lap around the free space of the factory, which returns to the start
pose and therefore gives slam_toolbox a real loop closure.

    # used by accept_factory_chain.py --move as well
    python3 drive_factory.py --waypoints "0,-2.2;7.2,-2.2;7.2,2.3;-1,2.3;-1,0;0,0"
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time

import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.qos import qos_profile_sensor_data
from tf2_msgs.msg import TFMessage

# Free space of factory_dynamic_1: walls x[-2,8] y[-3,3], rack huojia1 x[1,3] y[1.25,1.75],
# rack huojia2 x[4,6] y[-1.25,-0.75], obstacle x[2.5,3.5] y[0.12,0.62] at the start pose.
# The lap below keeps at least 0.6 m clearance from every obstacle.
FACTORY_LOOP = [(0.0, -2.2), (7.2, -2.2), (7.2, 2.3), (-1.0, 2.3), (-1.0, 0.0), (0.0, 0.0)]


def wrap(angle):
    while angle > math.pi:
        angle -= 2 * math.pi
    while angle < -math.pi:
        angle += 2 * math.pi
    return angle


def parse_waypoints(text):
    points = []
    for chunk in text.replace(';', ' ').split():
        x, y = chunk.split(',')
        points.append((float(x), float(y)))
    return points


class WaypointDriver:
    """Pure controller: feed it an (x, y, yaw) pose, get back a Twist command."""

    def __init__(self, waypoints, linear_speed=0.25, angular_speed=0.6, tolerance=0.15,
                 heading_gain=1.5, slow_radius=0.6, min_linear=0.08, turn_threshold=0.6):
        self.waypoints = list(waypoints)
        self.linear_speed = linear_speed
        self.angular_speed = angular_speed
        self.tolerance = tolerance
        self.heading_gain = heading_gain
        self.slow_radius = slow_radius
        self.min_linear = min_linear
        self.turn_threshold = turn_threshold
        self.index = 0
        self.travelled = 0.0
        self._last = None

    @property
    def finished(self):
        return self.index >= len(self.waypoints)

    @property
    def target(self):
        return None if self.finished else self.waypoints[self.index]

    def update(self, pose):
        x, y, yaw = pose
        if self._last is not None:
            self.travelled += math.hypot(x - self._last[0], y - self._last[1])
        self._last = (x, y, yaw)

        twist = Twist()
        while not self.finished:
            tx, ty = self.waypoints[self.index]
            distance = math.hypot(tx - x, ty - y)
            if distance >= self.tolerance:
                break
            self.index += 1
        if self.finished:
            return twist

        tx, ty = self.waypoints[self.index]
        distance = math.hypot(tx - x, ty - y)
        error = wrap(math.atan2(ty - y, tx - x) - yaw)
        twist.angular.z = max(-self.angular_speed, min(self.angular_speed, self.heading_gain * error))
        if abs(error) > self.turn_threshold:
            twist.linear.x = 0.0
        else:
            scale = min(1.0, distance / self.slow_radius)
            twist.linear.x = max(self.min_linear, self.linear_speed * scale)
        return twist


class OdomTracker:
    """Latest pose plus the full recorded trajectory.

    Each sample stores (sim time, x, y, yaw) in the odom frame together with the map->odom
    transform that slam_toolbox was publishing at that moment.  The Isaac odom frame is NOT
    aligned with the factory frame (fit_pose.py measures the offset), so the trajectory can only
    be drawn on the map through that transform.
    """

    def __init__(self):
        self.pose = None
        self.history = []
        self.map_to_odom = (0.0, 0.0, 0.0)

    def update(self, msg: Odometry):
        q = msg.pose.pose.orientation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        self.pose = (msg.pose.pose.position.x, msg.pose.pose.position.y, yaw)
        stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        if not self.history or stamp > self.history[-1][0]:
            self.history.append((stamp, *self.pose, *self.map_to_odom))

    def on_tf(self, msg: TFMessage):
        for t in msg.transforms:
            if t.header.frame_id == 'map' and t.child_frame_id == 'odom':
                q = t.transform.rotation
                self.map_to_odom = (
                    t.transform.translation.x, t.transform.translation.y,
                    math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--waypoints', default=';'.join(f'{x},{y}' for x, y in FACTORY_LOOP),
                    help='semicolon/comma separated odom-frame targets')
    ap.add_argument('--linear', type=float, default=0.25, help='m/s')
    ap.add_argument('--angular', type=float, default=0.6, help='rad/s')
    ap.add_argument('--tolerance', type=float, default=0.15, help='waypoint acceptance radius [m]')
    ap.add_argument('--waypoint-timeout', type=float, default=180.0, help='wall seconds per waypoint')
    ap.add_argument('--timeout', type=float, default=600.0, help='wall seconds for the whole run')
    ap.add_argument('--output', default='/home/admin/factory_slam/logs/drive_run.json')
    ap.add_argument('--path-csv', default='/home/admin/factory_slam/logs/drive_path.csv',
                    help='where to record the driven trajectory (sim time, x, y, yaw)')
    args = ap.parse_args()

    waypoints = parse_waypoints(args.waypoints)
    driver = WaypointDriver(waypoints, linear_speed=args.linear, angular_speed=args.angular,
                            tolerance=args.tolerance)
    tracker = OdomTracker()
    rclpy.init()
    node = rclpy.create_node('factory_drive')
    node.create_subscription(Odometry, '/odom', tracker.update, qos_profile_sensor_data)
    node.create_subscription(TFMessage, '/tf', tracker.on_tf, qos_profile_sensor_data)
    cmd = node.create_publisher(Twist, '/cmd_vel', 10)

    start = time.monotonic()
    waypoint_started = start
    reached = []
    aborted = None
    try:
        while rclpy.ok() and not driver.finished:
            rclpy.spin_once(node, timeout_sec=.05)
            if tracker.pose is None:
                continue
            if time.monotonic() - waypoint_started > args.waypoint_timeout:
                aborted = f'waypoint {driver.index} {driver.target} not reached in time'
                break
            if time.monotonic() - start > args.timeout:
                aborted = 'global timeout'
                break
            before = driver.index
            cmd.publish(driver.update(tracker.pose))
            if driver.index != before:
                reached.append({'index': before, 'target': list(waypoints[before]),
                                'wall_seconds': round(time.monotonic() - start, 2)})
                waypoint_started = time.monotonic()
    finally:
        for _ in range(20):
            cmd.publish(Twist())
            rclpy.spin_once(node, timeout_sec=.05)
        result = {
            'waypoints': waypoints,
            'reached': reached,
            'finished': driver.finished and aborted is None,
            'aborted': aborted,
            'travelled_m': round(driver.travelled, 3),
            'final_pose': [round(v, 4) for v in tracker.pose] if tracker.pose else None,
            'wall_seconds': round(time.monotonic() - start, 2),
        }
        if args.path_csv:
            import csv
            os.makedirs(os.path.dirname(os.path.abspath(args.path_csv)), exist_ok=True)
            with open(args.path_csv, 'w', newline='') as fh:
                writer = csv.writer(fh)
                writer.writerow(['sim_time', 'x', 'y', 'yaw',
                                 'map_odom_x', 'map_odom_y', 'map_odom_yaw'])
                writer.writerows([[f'{v:.6f}' for v in row] for row in tracker.history])
            result['path_csv'] = args.path_csv
            result['path_samples'] = len(tracker.history)
        with open(args.output, 'w') as fh:
            json.dump(result, fh, indent=2)
        print(json.dumps(result, indent=2), flush=True)
        node.destroy_node()
        rclpy.shutdown()
    if aborted:
        return 1
    print(f'PASS: factory lap finished, {result["travelled_m"]} m travelled.', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
