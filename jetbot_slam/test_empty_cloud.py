"""Regression: empty packets are skipped; an in-plane 2 m return survives."""
import os, subprocess, time, math
import rclpy
from sensor_msgs.msg import PointCloud2, LaserScan
from sensor_msgs_py.point_cloud2 import create_cloud_xyz32
from std_msgs.msg import Header
from rclpy.qos import qos_profile_sensor_data

binary = '/home/admin/ros2_ws/install/pointcloud_to_laserscan/lib/pointcloud_to_laserscan/pointcloud_to_laserscan_node'
p = subprocess.Popen([binary, '--ros-args', '-r', '__node:=empty_packet_test', '-r', 'cloud_in:=/test_cloud', '-r', 'scan:=/test_scan', '-p', 'skip_empty_clouds:=true', '-p', 'min_height:=-0.05', '-p', 'max_height:=0.05', '-p', 'range_max:=30.0'], stdout=subprocess.DEVNULL)
rclpy.init()
n = rclpy.create_node('empty_cloud_regression')
msgs = []
pub = n.create_publisher(PointCloud2, '/test_cloud', 10)
sub = n.create_subscription(LaserScan, '/test_scan', msgs.append, qos_profile_sensor_data)
def spin(seconds):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        rclpy.spin_once(n, timeout_sec=.05)
try:
    deadline = time.monotonic() + 8
    while pub.get_subscription_count() == 0 and time.monotonic() < deadline:
        spin(.1)
    assert pub.get_subscription_count() == 1, 'Test node did not subscribe'
    h = Header(frame_id='lidar_link', stamp=n.get_clock().now().to_msg())
    pub.publish(create_cloud_xyz32(h, []))
    spin(1)
    assert not msgs, 'An empty cloud generated a scan'
    pub.publish(create_cloud_xyz32(h, [(2.0, 0.0, 0.0)]))
    spin(1)
    assert len(msgs) == 1 and any(math.isclose(v, 2.0, abs_tol=.001) for v in msgs[0].ranges)
    assert len(msgs[0].ranges) == 360
    print('PASS: empty cloud skipped; z=0 point produces 2.0 m scan, 360 bins.', flush=True)
finally:
    n.destroy_node()
    rclpy.shutdown()
    p.terminate()
    try:
        p.wait(timeout=5)
    except subprocess.TimeoutExpired:
        p.kill()
