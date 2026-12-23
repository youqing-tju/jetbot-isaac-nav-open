"""Train and evaluate the role-separated randomized Lab navigation tasks."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import sys
import time
import traceback


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def episode_row(info, tasks):
    task = tasks[int(info["task_index"])]
    row = {"task_id": task["id"], "layout_id": task["layout_id"], "family": task["family"]}
    for key in ("success", "collision", "timeout", "stopped", "goal_is_final"):
        row[key] = bool(info[key])
    for key in ("position_error_m", "heading_error_rad", "hold_s", "min_clearance_m"):
        row[key] = float(info[key])
    row["steps"] = int(info["steps"])
    row["actual_linear_mps"] = float(info["actual_linear_mps"])
    row["actual_angular_rad_s"] = float(info["actual_angular_rad_s"])
    row["requires_clearance_window"] = bool(task.get("requires_clearance_window"))
    if row["collision"]:
        row["collision_sources"] = [name for name in ("contact", "cart", "obstacle", "wall")
                                    if bool(info.get(f"collision_{name}", False))]
    row["reward_components"] = {key.removeprefix("reward_"): float(value) for key, value in info.items()
                                if key.startswith("reward_")}
    if "reward_terminal_speed" in info:
        row["terminal_speed_return"] = float(info["reward_terminal_speed"])
    return row


def smoke_environment(env):
    import numpy as np
    import torch

    obs = env.reset()
    raw = env.unwrapped
    state = obs["state"]
    if state.shape != (env.num_envs, 10) or not np.isfinite(state).all():
        raise RuntimeError("Invalid randomized goal observation")
    valid = obs["depth_history"][:, :, 1].mean(axis=(1, 2, 3))
    if (valid <= 0).any() or not np.isfinite(obs["lidar_history"]).all():
        raise RuntimeError("Randomized Lab sensors failed to initialize")
    raw._candidate[:] = True
    raw._pre_physics_step(torch.full((env.num_envs, 2), 0.25, device=raw.device))
    if not (raw.wheel_targets.abs() > 0).all():
        raise RuntimeError("Policy action overwritten in terminal tolerance")
    obs, _, _, _ = env.step(np.zeros((env.num_envs, 2), dtype=np.float32))
    if not np.isfinite(obs["state"]).all():
        raise RuntimeError("Invalid randomized post-step observation")
    return {
        "num_envs": env.num_envs,
        "layouts": Counter(raw.scenarios.slot_layouts),
        "min_first_depth_valid_fraction": float(valid.min()),
        "goal_dimensions": state.shape[1],
        "goal_tolerance_preserves_policy_commands": True,
    }


def fit(args, env, tasks, report):
    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback

    from office_nav.fusion.model import FusionFeatureExtractor, adapt_goal_state_parameters

    n_steps = max(8, args.rollout_size // env.num_envs)
    actual_target = n_steps * env.num_envs
    if args.steps < actual_target or args.steps % actual_target:
        raise ValueError(f"The step budget must be a positive multiple of {actual_target}")
    model = PPO(
        "MultiInputPolicy", env, seed=args.seed, verbose=1, device=args.policy_device,
        learning_rate=args.learning_rate, n_steps=n_steps, batch_size=min(256, actual_target),
        n_epochs=2, gamma=.99, gae_lambda=.95, clip_range=.2, ent_coef=.005,
        policy_kwargs={
            "features_extractor_class": FusionFeatureExtractor,
            "features_extractor_kwargs": {"mode": "depth"}, "net_arch": [128, 128],
            "normalize_images": False,
        },
    )
    if args.parent is not None:
        parent = PPO.load(args.parent, device="cpu")
        model.policy.load_state_dict(adapt_goal_state_parameters(
            parent.policy.state_dict(), model.policy.state_dict(),
        ))
        if args.continuous_final_bearing is None:
            env.unwrapped.cfg.continuous_final_bearing = getattr(parent, "continuous_final_bearing", False)
        report["parent_sha256"] = file_hash(args.parent)
    model.continuous_final_bearing = env.unwrapped.cfg.continuous_final_bearing
    report["continuous_final_bearing"] = model.continuous_final_bearing
    if args.initial_action_std is not None:
        with torch.no_grad():
            model.policy.log_std.fill_(math.log(args.initial_action_std))
    encoder = model.policy.features_extractor
    if args.freeze_sensors or args.freeze_lidar:
        encoder.lidar_encoder.requires_grad_(False)
    if args.freeze_sensors:
        encoder.depth_temporal.requires_grad_(False)
    report["initial_action_std"] = model.policy.log_std.detach().exp().tolist()
    report["frozen_sensor_encoders"] = args.freeze_sensors
    report["frozen_lidar_encoder"] = args.freeze_sensors or args.freeze_lidar
    report["frozen_depth_encoder"] = args.freeze_sensors
    progress = Counter()
    finished = Counter()
    started_at = time.monotonic()

    class EvidenceCallback(BaseCallback):
        def _on_step(self):
            for done, info in zip(self.locals["dones"], self.locals["infos"]):
                if done:
                    row = episode_row(info, tasks)
                    row["environment_steps"] = self.num_timesteps
                    evidence.write(json.dumps(row) + "\n")
                    finished[row["family"]] += 1
                    progress["success" if row["success"] else "collision" if row["collision"] else "timeout"] += 1
            return True

        def _on_rollout_start(self):
            steps = self.num_timesteps
            early = args.save_first_rollout and steps == actual_target
            if steps > 0 and (early or steps % rollout_checkpoint == 0):
                self.model.save(args.out / f"step-{steps}.zip")
                evidence.flush()

    rollout_checkpoint = actual_target * max(1, math.ceil(args.checkpoint_every / actual_target))
    with (args.out / "episodes.jsonl").open("w", encoding="utf-8") as evidence:
        model.learn(total_timesteps=args.steps, callback=EvidenceCallback())
    path = args.out / "final.zip"
    model.save(path)
    restored = PPO.load(path, device=args.policy_device)
    action, _ = restored.predict(env.reset(), deterministic=True)
    if action.shape != (env.num_envs, 2):
        raise RuntimeError("Saved candidate did not reload to signed wheel actions")
    elapsed = time.monotonic() - started_at
    report.update(
        execution="train", steps=model.num_timesteps, rollout_steps=actual_target,
        steps_per_environment=n_steps, learning_rate=args.learning_rate,
        elapsed_wall_s=elapsed, environment_steps_per_s=model.num_timesteps / elapsed,
        checkpoint_sha256=file_hash(path), completed_by_family=dict(finished), outcomes=dict(progress),
    )


def replay_batches(tasks, slot_layouts, indices=None):
    queues = {layout: [] for layout in set(slot_layouts)}
    for index in range(len(tasks)) if indices is None else indices:
        task = tasks[index]
        if task["layout_id"] in queues:
            queues[task["layout_id"]].append(index)
    defaults = {layout: queue[0] for layout, queue in queues.items()}
    while any(queues.values()):
        batch, running = [], {}
        for slot, layout in enumerate(slot_layouts):
            queue = queues[layout]
            if queue:
                running[slot] = queue.pop(0)
            batch.append(running.get(slot, defaults[layout]))
        yield tuple(batch), running


def evaluate(args, env, tasks, report):
    from stable_baselines3 import PPO

    from office_nav.fusion.recovery_experiments import track_development_step

    model = PPO.load(args.model, env=env, device=args.policy_device)
    env.unwrapped.cfg.continuous_final_bearing = getattr(model, "continuous_final_bearing", False)
    report["continuous_final_bearing"] = env.unwrapped.cfg.continuous_final_bearing
    rows = []
    for batch, running in replay_batches(tasks, env.unwrapped.scenarios.slot_layouts):
        env.unwrapped.cfg.fixed_task_index = batch
        observation = env.reset()
        received = {}
        probes = {
            slot: {} for slot, index in running.items()
            if ("recovery_band" in tasks[index] or "recovery_wait" in tasks[index]
                or tasks[index]["family"] == "box")
        }
        for _ in range(max(tasks[index]["max_steps"] for index in running.values()) + 2):
            action, _ = model.predict(observation, deterministic=True)
            observation, _, done, infos = env.step(action)
            for slot, index in running.items():
                if slot in probes and slot not in received:
                    track_development_step(tasks[index], infos[slot], probes[slot], step_s=env.unwrapped.step_dt)
                if done[slot] and slot not in received:
                    episode = episode_row(infos[slot], tasks)
                    if episode["task_id"] != tasks[index]["id"]:
                        raise RuntimeError("Evaluation slot replayed the wrong task")
                    if slot in probes:
                        episode["development"] = probes[slot]
                    received[slot] = episode
            if len(received) == len(running):
                break
        else:
            raise RuntimeError("A frozen episode did not terminate at its recorded deadline")
        rows.extend(received[slot] for slot in running)
    if not rows:
        raise RuntimeError("No frozen episodes were evaluated")
    report.update(execution="evaluate", checkpoint_sha256=file_hash(args.model), episodes=rows)


def main():
    from isaaclab.app import AppLauncher
    from office_nav.fusion.randomized_tasks import read_bank
    from office_nav.fusion.rewards import RewardWeights

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bank", type=Path, required=True)
    parser.add_argument("--split", choices=("train", "validation", "test"), default="train")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--layout")
    parser.add_argument("--num-envs", type=int, default=6)
    parser.add_argument("--goal-mode", choices=("guided", "final"), required=True)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--steps", type=int, default=4096)
    parser.add_argument("--rollout-size", type=int, default=4096)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--initial-action-std", type=float)
    sensor_training = parser.add_mutually_exclusive_group()
    sensor_training.add_argument("--freeze-sensors", action="store_true")
    sensor_training.add_argument("--freeze-lidar", action="store_true", help="Fine-tune the depth encoder while keeping lidar frozen")
    parser.add_argument("--terminal-speed-weight", type=float, default=0.)
    parser.add_argument("--smoothness-weight", type=float, default=RewardWeights().smoothness)
    parser.add_argument("--box-risk-weight", type=float, default=0.)
    parser.add_argument("--box-risk-range-m", type=float, default=RewardWeights().risk_range_m)
    parser.add_argument(
        "--continuous-final-bearing", action=argparse.BooleanOptionalAction,
        help="Scale final-goal direction inside 0.12 m, inherited from the parent by default",
    )
    parser.add_argument("--checkpoint-every", type=int, default=32768)
    parser.add_argument("--save-first-rollout", action="store_true")
    parser.add_argument("--policy-device", default="cuda")
    parser.add_argument("--depth-only", action="store_true", help="Render the PPO depth stream without unused RGB")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--model", type=Path)
    mode.add_argument("--parent", type=Path)
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    if args.model is None and args.split != "train":
        parser.error("Only training manifests can be sampled for optimization")
    if args.model is not None and args.split == "train":
        parser.error("Frozen evaluation uses a validation or a test manifest")
    if args.num_envs < 1 or args.seed < 0 or args.learning_rate <= 0:
        parser.error("Provide positive environment count and learning rate, and a nonnegative seed")
    if args.initial_action_std is not None and (not math.isfinite(args.initial_action_std) or args.initial_action_std <= 0):
        parser.error("Initial action standard deviation must be positive and finite")
    if ((args.initial_action_std is not None or args.freeze_sensors or args.freeze_lidar)
            and (args.model is not None or args.smoke)):
        parser.error("PPO fine-tuning options require a training run")
    if not math.isfinite(args.terminal_speed_weight) or args.terminal_speed_weight < 0.:
        parser.error("Terminal speed weight must be finite and nonnegative")
    if args.model is not None and args.terminal_speed_weight:
        parser.error("Terminal speed weighting is for training runs")
    if any(not math.isfinite(weight) or weight < 0. for weight in (args.smoothness_weight, args.box_risk_weight)):
        parser.error("Smoothness and box risk weights must be finite and nonnegative")
    if not math.isfinite(args.box_risk_range_m) or args.box_risk_range_m <= 0.:
        parser.error("The box risk range must be positive and finite")
    if args.model is not None and args.continuous_final_bearing is not None:
        parser.error("Evaluation uses the final-bearing encoding stored in the checkpoint")
    bank = read_bank(args.bank, expected_split=args.split)
    args.out.mkdir(parents=True, exist_ok=False)
    app = AppLauncher(args).app
    env = None
    try:
        from isaaclab_ext.fusion_sb3 import JointFusionVecEnvWrapper
        from isaaclab_ext.office_fusion_env_impl import OfficeFusionEnv, OfficeFusionEnvCfg

        cfg = OfficeFusionEnvCfg()
        cfg.sim.device = args.device
        cfg.scene.num_envs = args.num_envs
        cfg.seed = args.seed
        cfg.task_file = str(args.bank)
        cfg.randomized_split = args.split
        cfg.randomized_layout = args.layout
        cfg.goal_mode = args.goal_mode
        cfg.terminal_speed_weight = args.terminal_speed_weight
        cfg.smoothness_weight = args.smoothness_weight
        cfg.box_risk_weight = args.box_risk_weight
        cfg.box_risk_range_m = args.box_risk_range_m
        cfg.continuous_final_bearing = bool(args.continuous_final_bearing)
        if args.depth_only:
            cfg.scene.camera.data_types = ["depth"]
        env = JointFusionVecEnvWrapper(OfficeFusionEnv(cfg=cfg, render_mode=None))
        report = smoke_environment(env)
        report.update(
            bank_sha256=file_hash(args.bank), split=args.split, goal_mode=args.goal_mode, seed=args.seed,
            camera_data_types=list(cfg.scene.camera.data_types),
            terminal_speed_weight=cfg.terminal_speed_weight,
            smoothness_weight=cfg.smoothness_weight, box_risk_weight=cfg.box_risk_weight,
            box_risk_range_m=cfg.box_risk_range_m,
            continuous_final_bearing=env.unwrapped.cfg.continuous_final_bearing,
        )
        print("RANDOMIZED_LAB_SMOKE " + json.dumps(report), flush=True)
        if args.model is not None:
            evaluate(args, env, bank["tasks"], report)
        elif not args.smoke:
            fit(args, env, bank["tasks"], report)
        (args.out / "result.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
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
