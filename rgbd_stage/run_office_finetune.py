"""Fine-tune or independently evaluate a checkpoint in the full Office."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import traceback
from dataclasses import asdict
from datetime import datetime
from pathlib import Path


REPO = Path(__file__).resolve().parents[1]
CONFIG_DIR = REPO / "office_nav/configs/fusion"
sys.path.insert(0, str(REPO))


def load_checkpoint(path, args):
    from stable_baselines3 import PPO

    return PPO.load(
        str(path), device=args.device, n_envs=1, n_steps=args.rollout,
        batch_size=64, n_epochs=2, learning_rate=args.learning_rate, clip_range=0.15,
        target_kl=0.02, seed=args.seed,
    )


def next_checkpoint_steps(limit, rollout, seconds_left, seconds_per_step):
    """Fit complete rollouts into the remaining time with a save margin."""
    usable = max(0.0, seconds_left - 10.0)
    rollouts = int(usable / (rollout * seconds_per_step))
    return min(limit, rollouts * rollout)


def fine_tune(model, env, args):
    from stable_baselines3.common.monitor import Monitor
    from office_nav.fusion.release import sha256_file, write_json_atomic

    monitor = Monitor(
        env, str(args.out / "training.monitor.csv"),
        info_keywords=("task_id", "success", "collision", "timed_out", "position_error_m"),
    )
    model.set_env(monitor)
    start_steps = model.num_timesteps if args.resume else 0
    if not args.resume:
        model.policy.optimizer.state.clear()
    started = time.monotonic()
    training_steps = 0
    checkpoint = None
    stop_reason = "requested_steps"
    seconds_per_step = 1.0
    try:
        while training_steps < args.steps:
            steps = min(args.save_every, args.steps - training_steps)
            if args.stop_at is not None:
                steps = next_checkpoint_steps(
                    steps, args.rollout, args.stop_at.timestamp() - time.time(), seconds_per_step,
                )
                if steps == 0:
                    stop_reason = "deadline"
                    break
            segment_started = time.monotonic()
            model.learn(total_timesteps=steps, reset_num_timesteps=training_steps == 0 and not args.resume)
            training_steps += steps
            total_steps = start_steps + training_steps
            if model.num_timesteps != total_steps:
                raise RuntimeError(f"Office checkpoint step count {model.num_timesteps} != {total_steps}")
            checkpoint = args.out / f"office_finetune_{total_steps:06d}.zip"
            pending = args.out / ".checkpoint_pending.zip"
            model.save(pending)
            pending.replace(checkpoint)
            elapsed = time.monotonic() - segment_started
            seconds_per_step = max(0.01, 1.25 * elapsed / steps)
            write_json_atomic(args.out / "latest_checkpoint.json", {
                "steps": total_steps, "checkpoint": str(checkpoint), "sha256": sha256_file(checkpoint),
                "segment_fps": steps / elapsed, "saved_at": datetime.now().astimezone().isoformat(),
            })
            print(
                f"OFFICE_FIT_CHECKPOINT steps={total_steps} segment_fps={steps / elapsed:.2f} "
                f"path={checkpoint}", flush=True,
            )
    finally:
        monitor.close()
    if checkpoint is None:
        raise RuntimeError("The training window ended before a new checkpoint could be saved")
    return {
        "mode": "fit", "steps": training_steps, "start_steps": start_steps,
        "total_steps": start_steps + training_steps, "wall_s": time.monotonic() - started,
        "parent": str(args.model), "parent_sha256": sha256_file(args.model),
        "checkpoint": str(checkpoint), "checkpoint_sha256": sha256_file(checkpoint),
        "reward_weights": asdict(env.weights), "train_task_ids": [task.id for task in env.tasks],
        "seed": args.seed, "policy_device": args.device, "learning_rate": args.learning_rate,
        "optimizer_resumed": args.resume, "lab_timing": args.lab_timing,
        "policy_sensors": args.policy_sensors or args.lab_timing,
        "stop_reason": stop_reason, "stop_at": args.stop_at.isoformat() if args.stop_at else None,
    }


def evaluate(model, env, model_path, folder, *, max_steps=None):
    from office_nav.fusion.release import sha256_file

    folder.mkdir(exist_ok=False)
    episodes = []
    for task in env.tasks:
        observation, _ = env.reset(seed=task.seed, options={"task_id": task.id})
        budget = task.max_steps if max_steps is None else min(task.max_steps, max_steps)
        total_reward = 0.0
        minimum_clearance = math.inf
        info = None
        with (folder / f"{task.id}.jsonl").open("x", encoding="utf-8", buffering=1) as stream:
            for _ in range(budget):
                action, _ = model.predict(observation, deterministic=True)
                observation, reward, terminated, truncated, info = env.step(action)
                total_reward += reward
                if info["box_clearance_m"] is not None:
                    minimum_clearance = min(minimum_clearance, info["box_clearance_m"])
                stream.write(json.dumps(dict(info, reward=reward), allow_nan=False) + "\n")
                if terminated or truncated:
                    break
        env.drive.command((0.0, 0.0))
        outcome = (
            "collision" if info["collision"] else "success" if info["success"]
            else "timeout" if info["timed_out"] else "probe_finished"
        )
        row = {
            **info, "outcome": outcome, "family": task.family, "total_reward": total_reward,
            "min_box_clearance_m": minimum_clearance if task.obstacle else None,
            "final_wheel_targets_rad_s": env.drive.read()["wheel_target_rad_s"],
        }
        episodes.append(row)
        print(
            f"OFFICE_EVAL model={folder.name} task={task.id} outcome={outcome} "
            f"step={info['step']} distance={info['position_error_m']:.3f}",
            flush=True,
        )
    return {
        "model": str(model_path), "weight_sha256": sha256_file(model_path),
        "successes": sum(row["success"] for row in episodes),
        "collisions": sum(row["collision"] for row in episodes),
        "timeouts": sum(row["timed_out"] for row in episodes), "episodes": episodes,
    }


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("fit", "evaluate", "probe"))
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    parser.add_argument("--steps", type=int, default=2048)
    parser.add_argument("--rollout", type=int, default=128)
    parser.add_argument("--save-every", type=int)
    parser.add_argument("--resume", action="store_true", help="Continue from an Office PPO checkpoint")
    parser.add_argument("--learning-rate", type=float, default=3e-5)
    parser.add_argument("--lab-timing", action="store_true", help="Use 30 Hz physics and native 160x120 depth")
    parser.add_argument("--policy-sensors", action="store_true", help="Use native 160x120 depth without reading RGB")
    parser.add_argument("--stop-at", type=datetime.fromisoformat, help="Stop before a timezone-qualified ISO time")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--risk-weight", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--task-id", action="append", help="Evaluate selected development tasks")
    args = parser.parse_args()
    if args.rollout < 64 or args.rollout % 64 or args.steps <= 0 or args.steps % args.rollout:
        parser.error("Steps must be a positive multiple of the rollout, and rollout a multiple of 64")
    if args.save_every is None:
        args.save_every = 4 * args.rollout
    if args.save_every <= 0 or args.save_every % args.rollout:
        parser.error("--save-every must be a positive multiple of the rollout")
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error("--learning-rate must be finite and positive")
    if args.resume and args.mode != "fit":
        parser.error("--resume requires fit")
    if args.stop_at is not None and (args.mode != "fit" or args.stop_at.tzinfo is None):
        parser.error("--stop-at requires fit and an explicit timezone")
    if args.task_id and (args.mode != "evaluate" or args.split != "validation"):
        parser.error("--task-id is available only for development evaluation")
    if not math.isfinite(args.risk_weight) or args.risk_weight < 0:
        parser.error("Risk weight must be finite and nonnegative")
    if args.baseline and args.mode != "evaluate":
        parser.error("--baseline requires evaluate")
    args.model = args.model.resolve(strict=True)
    if args.baseline:
        args.baseline = args.baseline.resolve(strict=True)
    args.out = args.out.resolve()
    return args


def main():
    args = parse_args()
    from office_nav.fusion.release import sha256_file, write_json_atomic
    from office_nav.fusion.rewards import RewardWeights
    from office_nav.fusion.tasks import load_tasks

    split = "train" if args.mode in ("probe", "fit") else args.split
    task_path = CONFIG_DIR / f"office_finetune_{split}.json"
    tasks = load_tasks(task_path, expected_split=split)
    if args.task_id:
        task_by_id = {task.id: task for task in tasks}
        if len(set(args.task_id)) != len(args.task_id) or any(name not in task_by_id for name in args.task_id):
            raise ValueError(f"Expected distinct development task IDs: {args.task_id}")
        tasks = [task_by_id[name] for name in args.task_id]
    if args.mode == "probe":
        tasks = tasks[:2]
    args.out.mkdir(parents=True, exist_ok=False)
    from isaacsim import SimulationApp

    experience = Path(os.environ["JETBOT_ISAAC"]) / "apps/isaacsim.exp.full.kit"
    simulation_app = SimulationApp({
        "headless": True, "fast_shutdown": True, "multi_gpu": False,
        "width": 640, "height": 480, "extra_args": ["--enable", "isaacsim.ros2.bridge"],
    }, experience=str(experience))
    env = None
    try:
        import torch
        from rgbd_stage.full_office_env import FullOfficeEnv

        torch.set_num_threads(1)
        model = load_checkpoint(args.model, args)
        weights = RewardWeights(risk=args.risk_weight)
        env = FullOfficeEnv(
            simulation_app, tasks, model.observation_space, model.action_space, weights,
            lab_timing=args.lab_timing, policy_sensors=args.policy_sensors,
        )
        print(f"OFFICE_READY tasks={len(tasks)} mode={args.mode} split={split}", flush=True)
        if args.mode == "fit":
            report = fine_tune(model, env, args)
            env = None
        else:
            report = {"mode": args.mode}
            if args.baseline:
                baseline = load_checkpoint(args.baseline, args)
                report["baseline"] = evaluate(baseline, env, args.baseline, args.out / "baseline")
                del baseline
            report["candidate"] = evaluate(
                model, env, args.model, args.out / "candidate",
                max_steps=8 if args.mode == "probe" else None,
            )
        report.update(
            split=split, task_file=str(task_path), task_sha256=sha256_file(task_path),
            lab_timing=args.lab_timing, policy_sensors=args.policy_sensors or args.lab_timing,
        )
        write_json_atomic(args.out / "report.json", report)
        print(f"OFFICE_REPORT {args.out / 'report.json'}", flush=True)
    except Exception as exc:
        traceback.print_exc()
        sys.stderr.flush()
        write_json_atomic(args.out / "error.json", {"error": str(exc), "mode": args.mode, "split": split})
        raise
    finally:
        try:
            if env is not None:
                env.close()
        finally:
            simulation_app.close(wait_for_replicator=False)


if __name__ == "__main__":
    main()
