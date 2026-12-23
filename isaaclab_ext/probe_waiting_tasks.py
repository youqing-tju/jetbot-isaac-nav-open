"""Check a blocked-then-clear cart episode with Isaac Lab physics and sensors."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import traceback

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    from isaaclab.app import AppLauncher
    from office_nav.fusion.randomized_tasks import read_bank

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bank", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    bank = read_bank(args.bank, expected_split="train")
    cases = [
        (index, task) for index, task in enumerate(bank["tasks"])
        if task.get("requires_clearance_window")
    ][:2]
    if len(cases) != 2:
        raise ValueError("Two certified waiting cases are required")
    args.out.mkdir(parents=True, exist_ok=False)
    app = AppLauncher(args).app
    env = None
    try:
        from isaaclab_ext.fusion_sb3 import JointFusionVecEnvWrapper
        from isaaclab_ext.office_fusion_env_impl import OfficeFusionEnv, OfficeFusionEnvCfg

        cfg = OfficeFusionEnvCfg()
        cfg.sim.device = args.device
        cfg.seed = bank["waiting_seed"]
        cfg.scene.num_envs = len(cases)
        cfg.randomized_split = "train"
        cfg.randomized_layout = cases[0][1]["layout_id"]
        cfg.task_file = str(args.bank)
        env = JointFusionVecEnvWrapper(OfficeFusionEnv(cfg=cfg, render_mode=None))
        env.unwrapped.cfg.fixed_task_index = tuple(index for index, _ in cases)
        observation = env.reset()
        probes = [{} for _ in cases]
        terminal_tick = max(round(task["cart"]["clear_s"] * 10) + 6 for _, task in cases)
        with (args.out / "states.jsonl").open("w", encoding="utf-8") as trace:
            for tick in range(terminal_tick + 1):
                if tick:
                    observation, _, done, _ = env.step(np.zeros((len(cases), 2), dtype=np.float32))
                    if done.any():
                        raise RuntimeError("Stationary waiting probe ended before the cart cleared")
                front = observation["lidar_history"][:, -1, 165:196].min(axis=1) * 12
                xy = env.unwrapped._local_xy().cpu().numpy()
                yaw = env.unwrapped.robot.data.heading_w.cpu().numpy()
                poses = (env.unwrapped.cart.data.root_pos_w[:, :2]
                         - env.unwrapped.scene.env_origins[:, :2]).cpu().numpy()
                for index, (_, task) in enumerate(cases):
                    motion = task["cart"]
                    direction = np.subtract(motion["block_xy"], xy[index])
                    angle = np.arctan2(direction[1], direction[0]) - yaw[index]
                    center_bin = round(np.degrees(angle) + 180)
                    nearby = np.arange(center_bin - 2, center_bin + 3) % 360
                    cart_ray = float(observation["lidar_history"][index, -1, nearby].min() * 12)
                    row = {"task_id": task["id"], "time_s": tick / 10, "cart_xy": poses[index].tolist(),
                           "front_min_m": float(front[index]), "robot_xy": xy[index].tolist(),
                           "cart_direction_range_m": cart_ray}
                    trace.write(json.dumps(row) + "\n")
                    if tick == 0:
                        probes[index]["parked"] = row
                    if tick == round((motion["block_s"] + motion["leave_s"]) * 5):
                        probes[index]["blocked"] = row
                    if tick == round(motion["clear_s"] * 10) + 4:
                        probes[index]["cleared"] = row
        for result, (_, task) in zip(probes, cases):
            motion = task["cart"]
            for tag, key in (("blocked", "block_xy"), ("cleared", "exit_xy")):
                if np.linalg.norm(np.subtract(result[tag]["cart_xy"], motion[key])) > .04:
                    raise RuntimeError(f"Cart pose disagrees with the {tag} time window")
            if result["blocked"]["cart_direction_range_m"] + .20 >= result["cleared"]["cart_direction_range_m"]:
                raise RuntimeError("The blocked window did not change the observed forward clearance")
        (args.out / "result.json").write_text(json.dumps(probes, indent=2) + "\n", encoding="utf-8")
        print("WAITING_LAB_PROBE " + json.dumps(probes), flush=True)
    except Exception:
        details = traceback.format_exc()
        (args.out / "error.txt").write_text(details, encoding="utf-8")
        print(details, file=sys.stderr, flush=True)
        raise
    finally:
        if env is not None:
            env.close()
        app.close()


if __name__ == "__main__":
    main()
