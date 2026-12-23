#!/usr/bin/env python3
"""Gravity-aligned LiDAR slice filter for the factory SLAM chain.

The JetBot LiDAR is a 2D sensor on a wheeled chassis.  While the robot accelerates or turns the
chassis rolls/pitches by a fraction of a degree, so rays that leave the sensor plane horizontally
reach the (effectively infinite) ground plane many metres away.  Their height *in the sensor
frame* is still almost zero, so pointcloud_to_laserscan cannot reject them and slam_toolbox
rasterises phantom free-space fans outside the factory walls.

This node removes them by filtering in the gravity-aligned odom frame:
  1. look up odom -> <cloud frame> at the cloud stamp,
  2. move every point into odom,
  3. keep only points within +/-band of the sensor's own height (a level 2D slice),
  4. express the survivors back in the original cloud frame and republish them.

The output keeps the original frame_id and message fields, so pointcloud_to_laserscan keeps using
its usual height band and the TF chain (odom -> base_link -> lidar_link) is unchanged.
"""
from __future__ import annotations

import argparse
import math
import time

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import PointCloud2, PointField
from tf2_ros import Buffer, TransformListener


def quat_to_matrix(x, y, z, w):
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


class CloudFilter(Node):
    def __init__(self):
        super().__init__('factory_cloud_filter')
        self.declare_parameter('cloud_in', '/point_cloud')
        self.declare_parameter('cloud_out', '/point_cloud_level')
        self.declare_parameter('odom_frame', 'odom')
        self.declare_parameter('band', 0.10)
        self.declare_parameter('report_every', 100)

        self.band = float(self.get_parameter('band').value)
        self.odom_frame = self.get_parameter('odom_frame').value
        self.report_every = int(self.get_parameter('report_every').value)
        self.buffer = Buffer()
        self.listener = TransformListener(self.buffer, self)
        self.publisher = self.create_publisher(PointCloud2, self.get_parameter('cloud_out').value,
                                               qos_profile_sensor_data)
        self.create_subscription(PointCloud2, self.get_parameter('cloud_in').value,
                                 self.on_cloud, qos_profile_sensor_data)
        self.seen = 0
        self.kept = 0
        self.dropped_transform = 0

    def fields(self, msg):
        names = {f.name: f.offset for f in msg.fields}
        need = {'x', 'y', 'z'} - set(names)
        if need:
            raise ValueError(f'cloud is missing fields {sorted(need)}')
        return names

    def on_cloud(self, msg):
        try:
            names = self.fields(msg)
        except ValueError as exc:
            self.get_logger().error(str(exc), throttle_duration_sec=10)
            return
        count = msg.width * msg.height
        if count == 0 or len(msg.data) < count * msg.point_step:
            return
        dtype = np.dtype({'names': ['x', 'y', 'z'],
                          'formats': ['<f4', '<f4', '<f4'],
                          'offsets': [names['x'], names['y'], names['z']],
                          'itemsize': msg.point_step})
        points = np.frombuffer(msg.data, dtype=dtype)
        xyz = np.stack([points['x'], points['y'], points['z']], axis=1).astype(np.float64)
        good = np.isfinite(xyz).all(axis=1)
        xyz = xyz[good]
        if xyz.size == 0:
            return

        try:
            tf = self.buffer.lookup_transform(self.odom_frame, msg.header.frame_id,
                                              Time.from_msg(msg.header.stamp))
        except Exception:
            try:
                tf = self.buffer.lookup_transform(self.odom_frame, msg.header.frame_id, Time())
            except Exception as exc:
                self.dropped_transform += 1
                if self.dropped_transform % 50 == 1:
                    self.get_logger().warn(f'no {self.odom_frame} -> {msg.header.frame_id} TF yet: {exc}',
                                           throttle_duration_sec=10)
                return

        tr, rot = tf.transform.translation, tf.transform.rotation
        matrix = quat_to_matrix(rot.x, rot.y, rot.z, rot.w)
        origin = np.array([tr.x, tr.y, tr.z])
        in_odom = xyz @ matrix.T + origin
        keep = np.abs(in_odom[:, 2] - origin[2]) <= self.band
        kept = xyz[keep]
        self.seen += 1
        self.kept += int(keep.sum())
        if self.report_every and self.seen % self.report_every == 0:
            self.get_logger().info(f'clouds={self.seen} kept={self.kept} '
                                   f'dropped_no_tf={self.dropped_transform} band={self.band} m')

        out = PointCloud2()
        out.header = msg.header
        out.height = 1
        out.width = int(kept.shape[0])
        out.fields = [PointField(name=n, offset=4 * i, datatype=PointField.FLOAT32, count=1)
                      for i, n in enumerate(('x', 'y', 'z'))]
        out.is_bigendian = False
        out.point_step = 12
        out.row_step = 12 * out.width
        out.is_dense = True
        out.data = kept.astype('<f4').tobytes()
        self.publisher.publish(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    args, _ = ap.parse_known_args()
    rclpy.init(args=None)
    node = CloudFilter()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
