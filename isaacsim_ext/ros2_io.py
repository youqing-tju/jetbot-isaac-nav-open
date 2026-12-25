"""ROS2 bridge: publish/subscribe directly via rclpy within Isaac Sim.

Avoid OmniGraph because its Python node-wiring API changes substantially across Isaac Sim versions,
while rclpy remains stable. Enable the bundled ROS2 library
(isaacsim.ros2.bridge extension) to communicate over DDS with system ROS2 Humble.

Topic table (matches parameters in jetbot_navigation / jetbot_rl_controller):
  Publish: /scan (LaserScan), /odom (Odometry), /tf (odom->base_link),
        /tf_static (base_link->laser_frame / camera_link),
        /camera/rgb/image_raw, /camera/depth/image_raw
  Subscribe: /cmd_vel (Twist)
"""

import numpy as np
import rclpy
from geometry_msgs.msg import TransformStamped, Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image, LaserScan
from tf2_ros import StaticTransformBroadcaster, TransformBroadcaster

from jetbot import LIDAR_MAX_RANGE, LIDAR_MIN_RANGE

FRAME_ODOM = "odom"
FRAME_BASE = "base_link"
FRAME_LASER = "laser_frame"
FRAME_CAMERA = "camera_link"


class JetBotBridge(Node):
    """Each simulation step is externally driven: publish_* and spin_once for /cmd_vel."""

    def __init__(self, publish_camera: bool = True):
        super().__init__("jetbot_bridge")
        self.scan_pub = self.create_publisher(LaserScan, "/scan", qos_profile_sensor_data)
        self.odom_pub = self.create_publisher(Odometry, "/odom", 10)
        self.tf_broadcaster = TransformBroadcaster(self)
        self.tf_static = StaticTransformBroadcaster(self)
        self._camera_enabled = publish_camera
        if publish_camera:
            self.rgb_pub = self.create_publisher(Image, "/camera/rgb/image_raw", qos_profile_sensor_data)
            self.depth_pub = self.create_publisher(Image, "/camera/depth/image_raw", qos_profile_sensor_data)
        self._cmd = Twist()
        self.create_subscription(Twist, "/cmd_vel", self._on_cmd, 10)
        self._publish_static_tf()
        self.get_logger().info("jetbot_bridge ready: publishing /scan /odom /tf, subscribed to /cmd_vel")

    # ---------------- Subscription ----------------

    def _on_cmd(self, msg: Twist) -> None:
        self._cmd = msg

    @property
    def cmd_vel(self):
        """(linear_x, angular_z), used by the main loop to set wheel speeds."""
        return self._cmd.linear.x, self._cmd.angular.z

    # ---------------- Publication ----------------

    def publish_scan(self, ranges: np.ndarray) -> None:
        msg = LaserScan()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = FRAME_LASER
        msg.angle_min = 0.0
        msg.angle_max = 2.0 * np.pi
        msg.angle_increment = 2.0 * np.pi / len(ranges)
        msg.range_min = LIDAR_MIN_RANGE
        msg.range_max = LIDAR_MAX_RANGE
        msg.ranges = [float(r) for r in ranges]
        self.scan_pub.publish(msg)

    def publish_odometry(self, pos, quat, lin, ang) -> None:
        now = self.get_clock().now().to_msg()
        odom = Odometry()
        odom.header.stamp = now
        odom.header.frame_id = FRAME_ODOM
        odom.child_frame_id = FRAME_BASE
        odom.pose.pose.position.x, odom.pose.pose.position.y, odom.pose.pose.position.z = map(float, pos)
        # Isaac Sim quaternion order is (w, x, y, z); ROS uses (x, y, z, w).
        odom.pose.pose.orientation.x = float(quat[1])
        odom.pose.pose.orientation.y = float(quat[2])
        odom.pose.pose.orientation.z = float(quat[3])
        odom.pose.pose.orientation.w = float(quat[0])
        odom.twist.twist.linear.x, odom.twist.twist.linear.y, odom.twist.twist.linear.z = map(float, lin)
        odom.twist.twist.angular.x, odom.twist.twist.angular.y, odom.twist.twist.angular.z = map(float, ang)
        self.odom_pub.publish(odom)

        tf = TransformStamped()
        tf.header.stamp = now
        tf.header.frame_id = FRAME_ODOM
        tf.child_frame_id = FRAME_BASE
        tf.transform.translation.x, tf.transform.translation.y, tf.transform.translation.z = map(float, pos)
        tf.transform.rotation = odom.pose.pose.orientation
        self.tf_broadcaster.sendTransform(tf)

    def publish_camera(self, rgba: np.ndarray, depth: np.ndarray) -> None:
        if not self._camera_enabled:
            return
        now = self.get_clock().now().to_msg()

        rgb = Image()
        rgb.header.stamp = now
        rgb.header.frame_id = FRAME_CAMERA
        rgb.height, rgb.width = rgba.shape[:2]
        rgb.encoding = "rgb8"
        rgb.is_bigendian = False
        rgb.step = rgb.width * 3
        rgb.data = rgba[..., :3].astype(np.uint8).tobytes()
        self.rgb_pub.publish(rgb)

        d = Image()
        d.header.stamp = now
        d.header.frame_id = FRAME_CAMERA
        d.height, d.width = depth.shape[:2]
        d.encoding = "32FC1"
        d.is_bigendian = False
        d.step = d.width * 4
        d.data = depth.astype(np.float32).tobytes()
        self.depth_pub.publish(d)

    # ---------------- Internals ----------------

    def _publish_static_tf(self) -> None:
        """Static transform from base_link to sensor frame (matches mounting pose in jetbot.py)."""
        transforms = []
        for child, xyz in ((FRAME_LASER, (0.0, 0.0, 0.30)), (FRAME_CAMERA, (0.10, 0.0, 0.12))):
            tf = TransformStamped()
            tf.header.stamp = self.get_clock().now().to_msg()
            tf.header.frame_id = FRAME_BASE
            tf.child_frame_id = child
            tf.transform.translation.x, tf.transform.translation.y, tf.transform.translation.z = xyz
            tf.transform.rotation.w = 1.0
            transforms.append(tf)
        self.tf_static.sendTransform(transforms)


def create_bridge(publish_camera: bool = True) -> JetBotBridge:
    if not rclpy.ok():
        rclpy.init()
    return JetBotBridge(publish_camera=publish_camera)
