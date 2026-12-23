# -*- coding: utf-8 -*-
"""Send a NavigateToPose goal in WORLD coordinates and wait for the result.

    python3 nav2_factory/send_goal.py 7.2 2.3 [--yaw 0.0] [--timeout 900]

Exit code 0 iff the action reports SUCCEEDED within the (wall-clock) timeout.
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import rclpy
from action_msgs.msg import GoalStatus
from geometry_msgs.msg import PoseStamped
from nav2_msgs.action import NavigateToPose
from rclpy.action import ActionClient

from atomlib.frames import world_to_map


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('x', type=float)
    ap.add_argument('y', type=float)
    ap.add_argument('--yaw', type=float, default=0.0)
    ap.add_argument('--timeout', type=float, default=900.0,
                    help='wall-clock seconds (sim runs ~0.33x real time)')
    args = ap.parse_args()

    mx, my, myaw = world_to_map(args.x, args.y, args.yaw)
    # use_sim_time: the whole chain runs on the sim clock; a wall-clock node would
    # stamp goal poses in the future and trip TF extrapolation (same trap as
    # set_initial_pose.py, fixed 2026-10-10).
    rclpy.init(args=['--ros-args', '-p', 'use_sim_time:=true'])
    node = rclpy.create_node('factory_send_goal')
    client = ActionClient(node, NavigateToPose, 'navigate_to_pose')
    if not client.wait_for_server(timeout_sec=60.0):
        print('FAIL: navigate_to_pose action server not available', flush=True)
        node.destroy_node()
        rclpy.shutdown()
        return 2

    goal = NavigateToPose.Goal()
    goal.pose = PoseStamped()
    goal.pose.header.frame_id = 'map'
    goal.pose.header.stamp = node.get_clock().now().to_msg()
    goal.pose.pose.position.x = mx
    goal.pose.pose.position.y = my
    goal.pose.pose.orientation.z = math.sin(myaw / 2.0)
    goal.pose.pose.orientation.w = math.cos(myaw / 2.0)

    print(f'goal: world ({args.x:.3f}, {args.y:.3f}, {args.yaw:.3f}) -> '
          f'map ({mx:.3f}, {my:.3f}, {myaw:.3f})', flush=True)
    send_future = client.send_goal_async(goal)
    deadline = time.monotonic() + args.timeout
    while rclpy.ok() and not send_future.done() and time.monotonic() < deadline:
        rclpy.spin_once(node, timeout_sec=0.2)
    handle = send_future.result() if send_future.done() else None
    if handle is None or not handle.accepted:
        print('FAIL: goal rejected (or timeout while sending)', flush=True)
        node.destroy_node()
        rclpy.shutdown()
        return 3

    result_future = handle.get_result_async()
    while rclpy.ok() and not result_future.done() and time.monotonic() < deadline:
        rclpy.spin_once(node, timeout_sec=0.5)
    if not result_future.done():
        print('FAIL: timeout waiting for the result', flush=True)
        handle.cancel_goal_async()
        node.destroy_node()
        rclpy.shutdown()
        return 4
    status = result_future.result().status
    ok = status == GoalStatus.STATUS_SUCCEEDED
    print(f'result: status={status} ({"SUCCEEDED" if ok else "not succeeded"})')
    node.destroy_node()
    rclpy.shutdown()
    return 0 if ok else 5


if __name__ == '__main__':
    raise SystemExit(main())
