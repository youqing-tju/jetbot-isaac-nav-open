# -*- coding: utf-8 -*-
"""Plan C: pure end-to-end PPO navigation (no map, no planner).

The goal is given in the ODOM frame (eval/run_episode.py converts the world-frame
episode goal through the odom<->world anchor it measures at the start pose).
Everything else -- observation, inference, 10 Hz scan-driven control -- is the
shared PolicyRunner.

    python3 nav_rl/e2e_planner.py --model rl2d/models/ppo_e2e.zip --goal-odom 5.1 3.2

Exit codes: 0 reached, 3 sim-time budget exhausted, 5 no scan.
"""
from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import rclpy

from nav_rl.policy_runner import PolicyRunner


class E2ERunner(PolicyRunner):
    def __init__(self, model_path, goal_odom, max_sim_seconds=240.0,
                 scan_topic='/scan'):
        super().__init__('e2e_planner', model_path, max_sim_seconds,
                         scan_topic=scan_topic)
        self.final = tuple(goal_odom)

    def reference(self):
        return self.odom_pose

    def goal(self):
        return self.final

    def final_goal(self):
        return self.final


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--model', required=True)
    ap.add_argument('--goal-odom', nargs=2, type=float, required=True,
                    metavar=('X', 'Y'))
    ap.add_argument('--max-sim-seconds', type=float, default=240.0)
    ap.add_argument('--scan-topic', default='/scan')
    args = ap.parse_args()

    rclpy.init()
    runner = E2ERunner(args.model, args.goal_odom, args.max_sim_seconds,
                       scan_topic=args.scan_topic)
    code = runner.run()
    runner.destroy_node()
    rclpy.shutdown()
    return code


if __name__ == '__main__':
    raise SystemExit(main())
