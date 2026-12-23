"""DWB vs RL 对比实验驱动器（跑在系统 ROS2 Humble 侧）。

流程（对每个 scene x method x trial）：
  1. 通过 /goal_pose 发布目标点（两种方法接口统一）；
  2. 监听 /odom 记录轨迹，监听 /rl_nav/result（RL）或距离判定（DWB）判定结局；
  3. 汇总写 results/<时间戳>.csv。

用法（前置：仿真 + 对应 launch 已在跑）:
    python3 benchmarks/run_benchmark.py --method rl --trials 20 --out benchmarks/results
    python3 benchmarks/run_benchmark.py --method dwb --trials 20 --out benchmarks/results
DWB 模式需要 nav.launch.py（完整 Nav2）；RL 模式需要 rl_nav.launch.py。
"""

import argparse
import csv
import json
import math
import time
from pathlib import Path

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry
from rclpy.node import Node
from std_msgs.msg import String


class TrialRunner(Node):
    """单局执行：发目标 -> 记录轨迹 -> 等结果。RL 局由 /rl_nav/result 判终。"""

    def __init__(self, method: str, timeout: float):
        super().__init__(f"benchmark_{method}")
        self.method = method
        self.timeout = timeout
        self.goal_pub = self.create_publisher(PoseStamped, "/goal_pose", 10)
        self.create_subscription(Odometry, "/odom", self._on_odom, 10)
        self.create_subscription(String, "/rl_nav/result", self._on_rl_result, 10)
        self.path = []
        self.rl_outcome = None

    def _on_odom(self, msg):
        self.path.append((msg.pose.pose.position.x, msg.pose.pose.position.y,
                          msg.twist.twist.angular.z))

    def _on_rl_result(self, msg):
        self.rl_outcome = json.loads(msg.data)

    def run_trial(self, goal_xy, start_xy):
        self.path = []
        self.rl_outcome = None
        goal = PoseStamped()
        goal.header.frame_id = "map"
        goal.pose.position.x, goal.pose.position.y = float(goal_xy[0]), float(goal_xy[1])
        goal.pose.orientation.w = 1.0
        # 连发几次确保订阅方收到（新订阅者建立连接有延迟）
        for _ in range(5):
            self.goal_pub.publish(goal)
            rclpy.spin_once(self, timeout_sec=0.2)

        t0 = time.time()
        while time.time() - t0 < self.timeout:
            rclpy.spin_once(self, timeout_sec=0.1)
            if self.method == "rl" and self.rl_outcome is not None:
                break
            # DWB 模式：靠距离判定（课程规模够用，省去 BT action 集成）
            if self.method == "dwb" and self.path:
                if math.dist(self.path[-1][:2], goal_xy) < 0.3:
                    break

        duration = time.time() - t0
        reached = (
            (self.rl_outcome or {}).get("outcome") == "success"
            if self.method == "rl"
            else bool(self.path) and math.dist(self.path[-1][:2], goal_xy) < 0.3
        )
        length = sum(
            math.dist(self.path[i + 1][:2], self.path[i][:2])
            for i in range(len(self.path) - 1)
        )
        jerks = [abs(self.path[i + 1][2] - self.path[i][2]) for i in range(len(self.path) - 1)]
        return {
            "success": reached,
            "duration": round(duration, 2),
            "path_length": round(length, 3),
            "shortest_path": round(math.dist(start_xy, goal_xy), 3),
            "smoothness": round(sum(jerks) / len(jerks), 4) if jerks else 0.0,
            "rl_outcome": (self.rl_outcome or {}).get("outcome", ""),
        }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--method", required=True, choices=["dwb", "rl"])
    p.add_argument("--trials", type=int, default=20)
    p.add_argument("--timeout", type=float, default=120.0)
    p.add_argument("--out", default="benchmarks/results")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    rng = np.random.default_rng(args.seed)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    rclpy.init()
    node = TrialRunner(args.method, args.timeout)

    rows = []
    for i in range(args.trials):
        # room 场景可通行区内随机起终点（与 rl/env.py 的采样范围一致）
        start = rng.uniform([-2.6, -2.6], [2.6, 2.6])
        while True:
            goal = rng.uniform([-2.6, -2.6], [2.6, 2.6])
            if np.linalg.norm(goal - start) > 1.5:
                break
        result = node.run_trial(goal, start)
        rows.append({"trial": i, "method": args.method, **result})
        print(f"[bench] {args.method} trial {i + 1}/{args.trials}: {result}")

    node.destroy_node()
    rclpy.shutdown()

    csv_path = out_dir / f"{args.method}_{time.strftime('%Y%m%d_%H%M%S')}.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"[bench] 已写入 {csv_path}")


if __name__ == "__main__":
    main()
