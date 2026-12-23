#!/usr/bin/env python3
"""Wait until the nav2 NavigateToPose action server really accepts goals.

The per-run harness used to wait only for a lifecycle-manager log line, which is
not enough under parallel lanes: the goal then gets rejected
(`send_goal.py` exit 3) and the run is recorded as a bogus 1-second failure.
This waits for the action server itself (plus a working TF chain) so that a
"round" always means "a real navigation attempt".

    python3 eval/wait_nav_ready.py --timeout 180
"""
from __future__ import annotations

import argparse
import sys
import time

import rclpy
from rclpy.action import ActionClient
from nav2_msgs.action import NavigateToPose
from tf2_ros import Buffer, TransformListener


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--timeout', type=float, default=180.0)
    args = ap.parse_args()

    rclpy.init(args=['--ros-args', '-p', 'use_sim_time:=true'])
    node = rclpy.create_node('wait_nav_ready')
    client = ActionClient(node, NavigateToPose, 'navigate_to_pose')

    deadline = time.monotonic() + args.timeout
    server_ok = False
    while time.monotonic() < deadline:
        if client.wait_for_server(timeout_sec=5.0):
            server_ok = True
            break
    if not server_ok:
        print('FAIL: NavigateToPose action server not available', flush=True)
        node.destroy_node(); rclpy.shutdown(); return 2

    tf_buffer = Buffer()
    TransformListener(tf_buffer, node)
    tf_ok = False
    while time.monotonic() < deadline:
        rclpy.spin_once(node, timeout_sec=0.3)
        try:
            tf_buffer.lookup_transform('map', 'base_link', rclpy.time.Time(),
                                       timeout=rclpy.duration.Duration(seconds=0.3))
            tf_ok = True
            break
        except Exception:
            continue
    node.destroy_node(); rclpy.shutdown()
    if not tf_ok:
        print('FAIL: map->base_link TF not available', flush=True)
        return 3
    print('nav ready (action server + map->base_link TF)', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
