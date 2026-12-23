# -*- coding: utf-8 -*-
"""Plan B: Nav2 global path + PPO local control (hybrid).

Keeps Nav2's map/AMCL/planner (global structure, like the baseline) but replaces
the DWB controller with the trained policy: the node pulls a global path from the
planner server's ComputePathToPose action, picks a lookahead sub-goal (0.8 m, the
same rule the 2D env used in hybrid mode) and lets PPO drive /cmd_vel.

Requires: nav2_factory stack running (map_server, amcl, planner_server active).

    python3 nav_rl/hybrid_planner.py --model rl2d/models/ppo_hybrid.zip \
        --goal-world 7.2 2.3

Exit codes: 0 reached, 3 sim-time budget exhausted, 4 global planning failed
repeatedly, 5 no scan.
"""
from __future__ import annotations

import argparse
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped
from nav2_msgs.action import ComputePathToPose
from rclpy.action import ActionClient
from tf2_ros import Buffer, TransformException, TransformListener

from atomlib.frames import world_to_map
from atomlib.pathutil import polyline_lookahead

from nav_rl.policy_runner import PolicyRunner

LOOKAHEAD = 0.8          # default carrot horizon [m] (override: --horizon)
REPLAN_AFTER = 5.0        # sim seconds without progress -> new global path
MAX_PLAN_FAILURES = 3


class HybridRunner(PolicyRunner):
    def __init__(self, model_path, goal_world, max_sim_seconds=240.0, horizon=LOOKAHEAD,
                 scan_topic='/scan', avoid_corridor=False, map_yaml=None):
        super().__init__('hybrid_planner', model_path, max_sim_seconds,
                         scan_topic=scan_topic)
        self.horizon = float(horizon)
        gx, gy, _ = world_to_map(goal_world[0], goal_world[1])
        self.final = (gx, gy)
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.path_client = ActionClient(self, ComputePathToPose, 'compute_path_to_pose')
        self.path = None
        self._path_request = None
        self._plan_failures = 0
        self._progress_t = None
        self._progress_dist = None
        # --avoid-corridor: compute the A* route locally on a map where the whole
        # shuttle lane is blocked, so the robot detours instead of trying to time
        # a crossing it cannot win (crossing 3.3 s > obstacle period 3.0 s).
        self.avoid_corridor = bool(avoid_corridor)
        self._plan_map = None
        if self.avoid_corridor:
            import os as _os
            from rl2d.env import CORRIDOR_BLOCK_BOX
            from rl2d.factory2d import FactoryMap
            _map = map_yaml or _os.path.join(
                _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))),
                'factory_slam', 'maps', 'factory_map_nav.yaml')
            self._plan_map = FactoryMap.from_yaml(_map).with_boxes([CORRIDOR_BLOCK_BOX])
            print('[hybrid] avoid-corridor: local A* on a lane-blocked map', flush=True)

    def reference(self):
        try:
            t = self.tf_buffer.lookup_transform('map', 'base_link',
                                                rclpy.time.Time())
        except TransformException:
            return None
        q = t.transform.rotation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y),
                         1 - 2 * (q.y * q.y + q.z * q.z))
        return (t.transform.translation.x, t.transform.translation.y, yaw)

    # ---- global path management -------------------------------------------------
    def _request_path(self, ref):
        if self._path_request is not None:
            return
        goal = ComputePathToPose.Goal()
        goal.goal = PoseStamped()
        goal.goal.header.frame_id = 'map'
        goal.goal.header.stamp = self.get_clock().now().to_msg()
        goal.goal.pose.position.x = self.final[0]
        goal.goal.pose.position.y = self.final[1]
        goal.goal.pose.orientation.w = 1.0
        goal.use_start = False
        future = self.path_client.send_goal_async(goal)
        future.add_done_callback(self._on_path_response)
        self._path_request = future

    def _on_path_response(self, future):
        handle = future.result()
        if not handle.accepted:
            self._plan_failures += 1
            self._path_request = None
            return
        handle.get_result_async().add_done_callback(self._on_path_result)

    def _on_path_result(self, future):
        self._path_request = None
        result = future.result().result
        poses = result.path.poses
        if len(poses) < 2:
            self._plan_failures += 1
            print(f'[hybrid] planner returned {len(poses)} poses '
                  f'(failure {self._plan_failures}/{MAX_PLAN_FAILURES})', flush=True)
            return
        self._plan_failures = 0
        self.path = np.array([[p.pose.position.x, p.pose.position.y] for p in poses])
        print(f'[hybrid] global path: {len(poses)} poses', flush=True)

    # ---- PolicyRunner hooks -----------------------------------------------------
    def goal(self):
        ref = self.reference()
        if ref is None:
            return None
        # progress watchdog for replanning
        dist = math.hypot(self.final[0] - ref[0], self.final[1] - ref[1])
        now = self.t_last if self.t_last is not None else 0.0
        if self._progress_dist is None or dist < self._progress_dist - 0.05:
            self._progress_dist = dist
            self._progress_t = now
        elif self._progress_t is not None and now - self._progress_t > REPLAN_AFTER:
            print('[hybrid] no progress: replanning', flush=True)
            self.path = None
            self._progress_t = now
        if self.path is None:
            if self.avoid_corridor:
                from rl2d import spawn
                pts, _ = spawn.global_path(self._plan_map, (ref[0], ref[1]), self.final)
                if pts is None:
                    self._plan_failures += 1
                    return None
                self.path = np.asarray(pts, dtype=float)
                self._plan_failures = 0
                print(f'[hybrid] local A* path: {len(self.path)} pts (lane avoided)', flush=True)
            else:
                self._request_path(ref)
                return None
        # 2026-10-11 fix: shared polyline lookahead (atomlib/pathutil.py),
        # identical to rl2d/env.py::_subgoal so training and deployment match.
        if self.horizon <= 0.0:
            return self.final          # long-horizon variant: final goal, A* still used
        carrot = polyline_lookahead(self.path, ref[0], ref[1], self.horizon)
        if carrot is None:
            return self.final
        return (float(carrot[0]), float(carrot[1]))

    def final_goal(self):
        if self._plan_failures >= MAX_PLAN_FAILURES and self._done is None:
            self.finish(4, 'global planning failed repeatedly')
        return self.final


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--model', required=True)
    ap.add_argument('--goal-world', nargs=2, type=float, required=True,
                    metavar=('X', 'Y'))
    ap.add_argument('--max-sim-seconds', type=float, default=240.0)
    ap.add_argument('--horizon', type=float, default=LOOKAHEAD,
                    help='carrot horizon [m]; <=0 feeds the final goal (B1 long-horizon)')
    ap.add_argument('--scan-topic', default='/scan')
    ap.add_argument('--avoid-corridor', action='store_true',
                    help='plan the A* route around the shuttle lane (local planner)')
    ap.add_argument('--map', dest='map_yaml', default=None)
    args = ap.parse_args()

    rclpy.init()
    runner = HybridRunner(args.model, args.goal_world, args.max_sim_seconds,
                          horizon=args.horizon, scan_topic=args.scan_topic,
                          avoid_corridor=args.avoid_corridor, map_yaml=args.map_yaml)
    code = runner.run()
    runner.destroy_node()
    rclpy.shutdown()
    return code


if __name__ == '__main__':
    raise SystemExit(main())
