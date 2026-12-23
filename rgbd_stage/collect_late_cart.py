"""Collect validated cart-yield actions using the deployed Office observations."""

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def demonstration_action(pose, time_s, task):
    from office_nav.fusion.box_imitation import waypoint_wheel_action

    lane = task["cart"]["block_xy"]
    waiting = task["must_wait"] and time_s < task["cart"]["clear_s"] + .13
    goal = (lane[0], lane[1] - .60) if waiting else task["goal_xy"]
    if waiting and pose["xy"][1] >= goal[1] - .035:
        return np.zeros(2, dtype=np.float32), True
    actions, _ = waypoint_wheel_action(
        np.asarray([pose["xy"]]), np.asarray([pose["yaw_rad"]]), np.asarray([goal]),
    )
    return np.clip(actions[0], -1, 1), waiting


def sample_features(policy, records):
    import torch
    from office_nav.fusion.stop_imitation import cache_sensor_features

    observation = {key: np.stack([row[0][key] for row in records]) for key in records[0][0]}
    with torch.inference_mode():
        features = cache_sensor_features(policy.features_extractor, policy.obs_to_tensor(observation)[0])
    return {
        "state": observation["state"], "features": features.cpu().numpy(),
        "lidar_history": observation["lidar_history"],
        "action": np.stack([row[1] for row in records]),
        "dwell": np.zeros(len(records), dtype=bool),
        "yielding": np.array([row[2] for row in records]),
        "tick": np.array([row[3] for row in records]),
    }


def capture(app, args, tasks):
    import torch
    from stable_baselines3 import PPO
    from rgbd_stage.randomized_office_env import RandomizedOfficeEnv
    from rgbd_stage.run_randomized_office import spaces

    torch.set_num_threads(1)
    model = PPO.load(args.encoder, device="cuda")
    model.policy.set_training_mode(False)
    continuous = getattr(model, "continuous_final_bearing", False)
    observation_space, action_space = spaces()
    env = RandomizedOfficeEnv(
        app, tasks, observation_space, action_space,
        goal_mode="guided", continuous_final_bearing=continuous,
    )
    accepted, episodes = [], []
    try:
        for task in tasks:
            observation, _ = env.reset(options={"task_id": task["id"]})
            buffering, sampled = [], []
            crossing = None
            timeline = 0.
            with (args.out / (task["id"] + ".jsonl")).open("x", encoding="utf-8") as trace:
                for tick in range(task["max_steps"]):
                    reference, yielding = demonstration_action(env.previous, timeline, task)
                    if not observation["state"][-1]:
                        buffering.append((observation, reference.copy(), yielding, tick))
                    if len(buffering) >= 24:
                        sampled.append(sample_features(model.policy, buffering))
                        buffering.clear()
                    observation, _, terminated, truncated, info = env.step(reference)
                    timeline = info["simulation_s"]
                    trace.write(json.dumps(info, allow_nan=False) + "\n")
                    crossing = info["gate_pass_s"].get("cart")
                    if terminated or truncated or crossing is not None:
                        break
            if buffering:
                sampled.append(sample_features(model.policy, buffering))
            qualified = (
                crossing is not None and not info["collision"] and (not task["must_wait"]
                or crossing >= task["cart"]["clear_s"])
            )
            if qualified and sampled:
                data = {key: np.concatenate([part[key] for part in sampled]) for key in sampled[0]}
                data["task_id"] = np.asarray([task["id"]] * len(data["state"]))
                accepted.append(data)
            row = {"id": task["id"], "accepted": qualified, "cart_pass_s": crossing,
                   "cart_clear_s": task["cart"]["clear_s"], "collision": info["collision"],
                   "contacts": info["contacts"], "steps": info["step"], "requires_wait": task["must_wait"]}
            print("OFFICE_LATE_CART " + json.dumps(row), flush=True)
            episodes.append(row)
    finally:
        env.close()
    if sum(row["accepted"] and row["requires_wait"] for row in episodes) < args.min_wait:
        raise RuntimeError("Insufficient physically validated wait and resume examples")
    replay = args.out / "replay.npz"
    np.savez_compressed(replay, **{
        key: np.concatenate([part[key] for part in accepted]) for key in accepted[0]
    })
    report = {
        "split": "train", "kind": "retention", "bank_sha256": sha(args.bank),
        "parent_sha256": sha(args.encoder), "replay_sha256": sha(replay),
        "continuous_final_bearing": continuous, "samples": sum(len(part["state"]) for part in accepted),
        "episodes": episodes,
    }
    (args.out / "result.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bank", type=Path, required=True)
    parser.add_argument("--encoder", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--min-wait", type=int, default=2)
    args = parser.parse_args()
    bank = json.loads(args.bank.read_text(encoding="utf-8"))
    if bank["split"] != "train" or bank["status"] != "training_cart_curriculum":
        parser.error("The Office cart collector takes a dedicated training bank")
    if sha(Path(os.environ["JETBOT_RGBD_SCENE"])) != bank["scene_sha256"]:
        raise ValueError("Training bank and Office scene hashes differ")
    args.out.mkdir(parents=True, exist_ok=False)
    from isaacsim import SimulationApp

    experience = Path(os.environ["JETBOT_ISAAC"]) / "apps/isaacsim.exp.full.kit"
    app = SimulationApp({"headless": True, "fast_shutdown": True, "multi_gpu": False, "width": 640, "height": 480,
                         "extra_args": ["--enable", "isaacsim.ros2.bridge"]}, experience=str(experience))
    try:
        capture(app, args, bank["tasks"])
    finally:
        app.close()


if __name__ == "__main__":
    main()
