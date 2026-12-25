#!/usr/bin/env bash
# LiDAR angle-convention check: compare actual scan and pose with analytic room geometry,
# calculate fit errors for four angle mappings (offset 0/pi x clockwise/counterclockwise) to identify convention.
source /opt/ros/humble/setup.bash
python3 - <<'EOF'
import time
import numpy as np
import rclpy
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan
from tf2_ros import Buffer, TransformListener

rclpy.init()
node = rclpy.create_node("scan_align")
scan_holder = []
node.create_subscription(LaserScan, "/scan", lambda m: scan_holder.append(np.array(m.ranges)),
                         qos_profile_sensor_data)
tf_buffer = Buffer()
TransformListener(tf_buffer, node)

# Warm TF buffer for several seconds to accumulate data, otherwise occasional unconnected trees.
t0 = time.time()
while time.time() - t0 < 4:
    rclpy.spin_once(node, timeout_sec=0.2)
if not scan_holder:
    print("NO SCAN")
    raise SystemExit(1)
scan = scan_holder[-1]

tf = tf_buffer.lookup_transform("odom", "base_link", rclpy.time.Time())
rx, ry = tf.transform.translation.x, tf.transform.translation.y
q = tf.transform.rotation
yaw = np.arctan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
print(f"robot odom pose: ({rx:.3f}, {ry:.3f}) yaw={np.degrees(yaw):.1f}°", flush=True)

# Analytic room model: walls x=+/-3 y=+/-3; central 0.4 m square obstacle (six at origin without run_sim randomization).
def expected_ranges(px, py, heading, n=720):
    segs = [(-3, -3, 3, -3), (3, -3, 3, 3), (3, 3, -3, 3), (-3, 3, -3, -3)]
    for (bx1, by1, bx2, by2) in [(-0.2, -0.2, 0.2, 0.2)]:
        segs += [(bx1, by1, bx2, by1), (bx2, by1, bx2, by2),
                 (bx2, by2, bx1, by2), (bx1, by2, bx1, by1)]
    out = np.full(n, 8.0)
    for i in range(n):
        a = heading + 2 * np.pi * i / n
        dx, dy = np.cos(a), np.sin(a)
        best = 8.0
        for x1, y1, x2, y2 in segs:
            ex, ey = x2 - x1, y2 - y1
            denom = dx * ey - dy * ex
            if abs(denom) < 1e-9:
                continue
            t = ((x1 - px) * ey - (y1 - py) * ex) / denom
            u = ((x1 - px) * dy - (y1 - py) * dx) / denom
            if t > 0.01 and 0 <= u <= 1:
                best = min(best, t)
        out[i] = best
    return out

exp = expected_ranges(rx, ry, yaw, len(scan))
for name, transform in {
    "offset0_ccw": lambda s: s,
    "offset0_cw": lambda s: s[::-1],
    "offsetPI_ccw": lambda s: np.roll(s, len(s) // 2),
    "offsetPI_cw": lambda s: np.roll(s, len(s) // 2)[::-1],
}.items():
    s = transform(scan)
    err = np.abs(s - exp).mean()
    print(f"{name}: mean_abs_err={err:.3f}m", flush=True)

node.destroy_node()
rclpy.shutdown()
EOF
