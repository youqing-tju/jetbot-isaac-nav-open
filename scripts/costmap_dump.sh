#!/usr/bin/env bash
# Capture local costmap as PNG (DWB view of environment)
source /opt/ros/humble/setup.bash
python3 - <<'EOF'
import time
import numpy as np
import rclpy
from nav_msgs.msg import OccupancyGrid

rclpy.init()
node = rclpy.create_node("costmap_dump")
got = []
node.create_subscription(OccupancyGrid, "/local_costmap/costmap", lambda m: got.append(m), 10)
t0 = time.time()
while not got and time.time() - t0 < 8:
    rclpy.spin_once(node, timeout_sec=0.2)
if not got:
    print("NO COSTMAP")
    raise SystemExit(1)
m = got[-1]
grid = np.array(m.data, dtype=np.int16).reshape(m.info.height, m.info.width)
# 0-100 occupancy; -1 unknown. Visualization: unknown gray 128, free white 255, lethal black 0.
img = np.full_like(grid, 128, dtype=np.uint8)
known = grid >= 0
img[known] = (255 - (grid[known] * 255 // 100)).astype(np.uint8)
img = np.flipud(img)  # PGM convention: origin at lower left
from PIL import Image
Image.fromarray(img).save("/tmp/local_costmap.png")
info = m.info
print(f"size={info.width}x{info.height} res={info.resolution:.3f} origin=({info.origin.position.x:.2f},{info.origin.position.y:.2f})")
print(f"Lethal cells (>=99): {(grid>=99).sum()}  Inflation (50-98): {((grid>=50)&(grid<99)).sum()}  Free (0-10): {((grid>=0)&(grid<=10)).sum()}  Unknown (-1): {(grid<0).sum()}")
node.destroy_node()
rclpy.shutdown()
EOF
