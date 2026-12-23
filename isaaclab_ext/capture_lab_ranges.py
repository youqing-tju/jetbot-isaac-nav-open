"""Sample lidar histories from training layouts for retention calibration."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np


def sample(env, model, tasks, indices, max_steps):
    from isaaclab_ext.train_randomized_fusion import replay_batches

    raw = env.unwrapped
    frames, report = [], []
    for slots, active in replay_batches(tasks, raw.scenarios.slot_layouts, indices):
        raw.cfg.fixed_task_index = slots
        observation = env.reset()
        remaining = set(active)
        staged = {slot: [] for slot in remaining}
        for tick in range(max_steps):
            action, _ = model.predict(observation, deterministic=True)
            if tick % 4 == 0:
                for slot in remaining:
                    if observation["state"][slot, -1] == 0:
                        staged[slot].append((observation["lidar_history"][slot].copy(),
                                             observation["state"][slot].copy(), tasks[active[slot]]["id"]))
            observation, _, done, infos = env.step(action)
            for slot in tuple(remaining):
                if done[slot]:
                    kept = not infos[slot]["collision"]
                    if kept:
                        frames.extend(staged[slot])
                    report.append({"id": tasks[active[slot]]["id"], "kept": kept,
                                   "trajectory_complete": True, "steps": tick + 1})
                    remaining.remove(slot)
            if not remaining:
                break
        for slot in remaining:
            frames.extend(staged[slot])
            report.append({"id": tasks[active[slot]]["id"], "kept": True,
                           "trajectory_complete": False, "steps": max_steps})
    if not frames:
        raise RuntimeError("No usable training observations")
    return frames, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bank", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--num-envs", type=int, default=36)
    parser.add_argument("--max-steps", type=int, default=360)
    parser.add_argument("--per-group", type=int, default=3)
    from isaaclab.app import AppLauncher

    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    from office_nav.fusion.randomized_tasks import read_bank

    tasks = read_bank(args.bank, expected_split="train")["tasks"]
    grouped = defaultdict(list)
    rng = np.random.default_rng(8121)
    for index, task in enumerate(tasks):
        if task["family"] != "stop":
            grouped[task["layout_id"], task["family"]].append(index)
    indices = sorted(index for members in grouped.values()
                     for index in rng.choice(members, min(args.per_group, len(members)), replace=False))
    args.out.mkdir(exist_ok=False, parents=True)
    app = AppLauncher(args).app
    env = None
    try:
        from stable_baselines3 import PPO
        from isaaclab_ext.fusion_sb3 import JointFusionVecEnvWrapper
        from isaaclab_ext.office_fusion_env_impl import OfficeFusionEnv, OfficeFusionEnvCfg

        cfg = OfficeFusionEnvCfg()
        cfg.sim.device = args.device
        cfg.scene.num_envs = args.num_envs
        cfg.scene.camera.data_types = ["depth"]
        cfg.seed = 8121
        cfg.task_file = str(args.bank)
        cfg.randomized_split = "train"
        cfg.goal_mode = "guided"
        model = PPO.load(args.model, device="cuda")
        cfg.continuous_final_bearing = getattr(model, "continuous_final_bearing", False)
        env = JointFusionVecEnvWrapper(OfficeFusionEnv(cfg=cfg, render_mode=None))
        frames, episodes = sample(env, model, tasks, indices, args.max_steps)
        replay = args.out / "range-observations.npz"
        lidar_history, state, task_id = zip(*frames, strict=True)
        np.savez_compressed(replay, lidar_history=lidar_history, state=state, task_id=task_id)
        report = {
            "split": "train", "samples": len(frames), "seed": 8121,
            "bank_sha256": hashlib.sha256(args.bank.read_bytes()).hexdigest(),
            "model_sha256": hashlib.sha256(args.model.read_bytes()).hexdigest(),
            "replay_sha256": hashlib.sha256(replay.read_bytes()).hexdigest(), "episodes": episodes,
        }
        (args.out / "result.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    finally:
        if env is not None:
            env.close()
        app.close()


if __name__ == "__main__":
    main()
