"""Train a matched lidar or temporal-depth PPO policy in Isaac Lab."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path


REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))


def _joint_preflight(args):
    from office_nav.fusion.joint_curriculum import (
        PPO_PARAMETERS, joint_attempt_root, task_file_binding, validate_joint_budget,
        validate_segment_parent,
    )
    from office_nav.fusion.release import read_joint_checkpoint, validate_joint_training_files
    from office_nav.fusion.tasks import CONFIG_DIR

    if args.mode != "depth" or any(
        argument is not None for argument in (args.finetune_from, args.validation_file, args.learning_rate)
    ):
        raise ValueError("Joint training requires depth mode, the fixed validation files and the prescribed PPO parameters")
    train, validation = validate_joint_training_files(args.joint_stage, args.train_file)
    segment, checkpoints = validate_joint_budget(
        args.joint_stage, args.joint_segment_start, args.steps, args.num_envs,
        args.rollout_size, args.checkpoint_interval, args.seed, smoke=args.joint_smoke,
    )
    run_dir = Path(args.out).resolve()
    run_root = joint_attempt_root(run_dir, segment, REPO, smoke=args.joint_smoke)
    if run_dir.exists():
        raise FileExistsError(f"Joint training requires a fresh attempt directory: {run_dir}")
    common = {
        "code_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip(),
        "run_root": str(run_root),
        "smoke": args.joint_smoke,
        "seed": args.seed,
        "num_envs": args.num_envs,
        "rollout_size": args.rollout_size,
        "validation_files": {role: task_file_binding(path) for role, path in validation.items()},
        **PPO_PARAMETERS,
    }
    parent = None
    if args.resume is not None:
        parent = read_joint_checkpoint(args.resume)
        if not args.resume.resolve().is_relative_to(run_root) or any(parent.get(key) != value for key, value in common.items()):
            raise ValueError("Joint checkpoint training contract or run lineage differs")
        parent_train, _ = validate_joint_training_files(
            parent["stage"], CONFIG_DIR / f"joint_stage_{parent['stage']}_train.json"
        )
        if any(parent.get(key) != value for key, value in task_file_binding(parent_train).items()):
            raise ValueError("Parent checkpoint was produced with a different training file")
    initial_steps = validate_segment_parent(segment, parent, smoke=args.joint_smoke)
    binding = {
        **common,
        **task_file_binding(train),
        "stage": segment.stage,
        "segment_start": segment.start_steps,
        "segment_target": segment.target_steps,
        "initial_steps": initial_steps,
        "parent_weight_sha256": parent["weight_sha256"] if parent is not None else None,
        "parent_model": str(args.resume.resolve()) if args.resume is not None else None,
    }
    return run_dir, train, checkpoints, binding, parent


def _train_joint(args, setup):
    import stable_baselines3 as sb3
    from stable_baselines3 import PPO
    from stable_baselines3.common.logger import configure

    from isaaclab_ext.fusion_sb3 import JointFusionVecEnvWrapper
    from isaaclab_ext.office_fusion_env_impl import OfficeFusionEnv, OfficeFusionEnvCfg
    from office_nav.fusion.evidence import FusionEpisodeEvidenceCallback, validate_episode_jsonl
    from office_nav.fusion.joint_curriculum import PPO_PARAMETERS
    from office_nav.fusion.model import FusionFeatureExtractor
    from office_nav.fusion.release import read_joint_checkpoint, write_json_atomic
    from office_nav.fusion.tasks import load_tasks
    from office_nav.fusion.training import JointCheckpointCallback, learning_timesteps, validate_joint_ppo

    run_dir, train, checkpoints, binding, parent = setup
    initial_steps = binding["initial_steps"]
    cfg = OfficeFusionEnvCfg()
    cfg.scene.num_envs = args.num_envs
    cfg.seed = args.seed
    cfg.task_file = str(train)
    cfg.joint_avoidance = True
    cfg.joint_initial_rollout = initial_steps // args.rollout_size
    model = None
    if parent is not None:
        model = PPO.load(str(args.resume), env=None, device=args.policy_device)
        validate_joint_ppo(model, parent)
    run_dir.mkdir(parents=True, exist_ok=False)
    config = {
        **binding,
        "mode": "depth",
        "n_steps_per_env": args.rollout_size // args.num_envs,
        "checkpoint_steps": list(checkpoints),
        "policy_device": args.policy_device,
        "sb3_version": sb3.__version__,
        "final_steps": initial_steps,
    }
    write_json_atomic(run_dir / "config.json", config)
    env = JointFusionVecEnvWrapper(OfficeFusionEnv(cfg=cfg, render_mode=None))
    try:
        if model is None:
            model = PPO(
                "MultiInputPolicy", env, seed=args.seed, verbose=1, device=args.policy_device,
                n_steps=config["n_steps_per_env"], **PPO_PARAMETERS,
                policy_kwargs=dict(
                    features_extractor_class=FusionFeatureExtractor,
                    features_extractor_kwargs={"mode": "depth"},
                    net_arch=[128, 128],
                    normalize_images=False,
                ),
            )
        else:
            model.set_env(env, force_reset=True)
        model.set_logger(configure(str(run_dir / "evidence"), ["stdout", "json"]))
        evidence = FusionEpisodeEvidenceCallback(
            run_dir, load_tasks(train, expected_split="train"),
            joint_env=env.unwrapped, joint_stage=binding["stage"],
        )
        checkpoint = JointCheckpointCallback(run_dir, checkpoints, binding)
        initial_updates = int(model._n_updates)
        started = time.perf_counter()
        steps = learning_timesteps(args.steps, initial_steps, resume=parent is not None)
        model.learn(
            total_timesteps=steps, reset_num_timesteps=parent is None,
            callback=[checkpoint, evidence], log_interval=None,
        )
        elapsed = time.perf_counter() - started
        if model.num_timesteps != args.steps:
            raise RuntimeError(f"Joint PPO stopped at {model.num_timesteps}, expected {args.steps}")
        weight = run_dir / "checkpoints" / str(args.steps) / f"checkpoint_{args.steps}_steps.zip"
        saved = read_joint_checkpoint(weight)
        throughput = {
            "mode": "depth",
            "steps": args.steps,
            "target_steps": args.steps,
            "resumed_from_steps": initial_steps,
            "steps_this_run": steps,
            "episodes_recorded": validate_episode_jsonl(run_dir / "evidence" / "episodes.jsonl", joint=True),
            "ppo_updates_this_run": int(model._n_updates) - initial_updates,
            "ppo_iterations_this_run": steps // args.rollout_size,
            "num_envs": args.num_envs,
            "elapsed_s": elapsed,
            "env_steps_per_wall_s": steps / elapsed,
            "short_training": args.joint_smoke,
            "test_split_accessed": False,
        }
        config.update(final_steps=args.steps, final_weight_sha256=saved["weight_sha256"])
        write_json_atomic(run_dir / "config.json", config)
        write_json_atomic(run_dir / "throughput.json", throughput)
        write_json_atomic(run_dir / "segment_complete.json", {
            "step": args.steps, "weight_sha256": saved["weight_sha256"], "n_updates": saved["n_updates"],
        })
        print(f"FUSION_JOINT_TRAIN_DONE {json.dumps(throughput)}", flush=True)
    finally:
        env.close()


def main():
    from isaaclab.app import AppLauncher

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("lidar", "depth"), required=True)
    parser.add_argument("--num-envs", type=int, default=2)
    parser.add_argument("--steps", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--out", required=True)
    parser.add_argument("--policy-device", default="cuda")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--resume", type=Path)
    source.add_argument("--finetune-from", type=Path)
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--checkpoint-interval", type=int, default=50_000)
    parser.add_argument("--rollout-size", type=int)
    parser.add_argument("--train-file", default=str(REPO / "office_nav/configs/fusion/train.json"))
    parser.add_argument("--validation-file")
    parser.add_argument("--joint-stage", choices=("a", "b", "c"))
    parser.add_argument("--joint-segment-start", type=int)
    parser.add_argument("--joint-smoke", action="store_true")
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    from office_nav.fusion.release import validate_training_files

    joint = None
    if args.joint_stage is not None:
        joint = _joint_preflight(args)
    else:
        if args.joint_smoke or args.joint_segment_start is not None:
            parser.error("Joint segment arguments require --joint-stage")
        train_file, validation_file = validate_training_files(
            args.train_file, args.validation_file or REPO / "office_nav/configs/fusion/validation.json"
        )
    app_launcher = AppLauncher(args)
    simulation_app = app_launcher.app

    try:
        if joint is not None:
            _train_joint(args, joint)
            return
        import stable_baselines3 as sb3
        from stable_baselines3 import PPO
        from stable_baselines3.common.logger import configure

        from isaaclab_rl.sb3 import Sb3VecEnvWrapper
        from isaaclab_ext.office_fusion_env_impl import OfficeFusionEnv, OfficeFusionEnvCfg
        from office_nav.fusion.evidence import (
            FusionEpisodeEvidenceCallback,
            validate_episode_jsonl,
        )
        from office_nav.fusion.model import FusionFeatureExtractor
        from office_nav.fusion.release import write_model_manifest
        from office_nav.fusion.tasks import load_tasks
        from office_nav.fusion.training import (
            FusionCheckpointCallback,
            aligned_steps_per_env,
            finetune_total_steps,
            flush_ppo_training_metrics,
            learning_timesteps,
            steps_per_env_for_rollout,
        )

        if args.steps < 32 or args.num_envs < 1:
            raise ValueError("Short training requires at least 32 steps and one environment")
        if args.learning_rate is not None and args.learning_rate <= 0:
            raise ValueError("Learning rate must be positive")
        run_dir = Path(args.out)
        run_dir.mkdir(parents=True, exist_ok=True)
        config_path = run_dir / "config.json"
        previous_config = {}
        if args.resume is not None and config_path.is_file():
            previous_config = json.loads(config_path.read_text(encoding="utf-8"))
        cfg = OfficeFusionEnvCfg()
        cfg.scene.num_envs = args.num_envs
        cfg.seed = args.seed
        cfg.task_file = str(train_file)
        env = Sb3VecEnvWrapper(OfficeFusionEnv(cfg=cfg, render_mode=None))
        steps_per_env = (
            steps_per_env_for_rollout(args.steps, args.num_envs, args.rollout_size)
            if args.rollout_size is not None
            else aligned_steps_per_env(args.steps, args.num_envs)
        )
        batch_size = min(256, steps_per_env * args.num_envs)
        requested_learning_rate = (
            args.learning_rate if args.learning_rate is not None else 3e-4
        )
        if args.resume is None and args.finetune_from is None:
            model = PPO(
                "MultiInputPolicy",
                env,
                seed=args.seed,
                verbose=1,
                device=args.policy_device,
                learning_rate=requested_learning_rate,
                n_steps=steps_per_env,
                batch_size=batch_size,
                n_epochs=2,
                gamma=0.99,
                gae_lambda=0.95,
                clip_range=0.2,
                ent_coef=0.005,
                policy_kwargs=dict(
                    features_extractor_class=FusionFeatureExtractor,
                    features_extractor_kwargs=dict(mode=args.mode),
                    net_arch=[128, 128],
                    normalize_images=False,
                ),
            )
        elif args.finetune_from is not None:
            model = PPO.load(
                str(args.finetune_from),
                env=env,
                device=args.policy_device,
                learning_rate=requested_learning_rate,
                n_steps=steps_per_env,
                batch_size=batch_size,
            )
            if float(model.lr_schedule(0.5)) != requested_learning_rate:
                raise ValueError("Loaded PPO learning-rate schedule does not match --learning-rate")
        else:
            overrides = {}
            if args.learning_rate is not None:
                overrides["learning_rate"] = args.learning_rate
            model = PPO.load(
                str(args.resume), env=env, device=args.policy_device, **overrides
            )
            if model.n_envs != args.num_envs:
                raise ValueError("Resume requires the original --num-envs value")
            if (
                args.rollout_size is not None
                and model.n_steps * model.n_envs != args.rollout_size
            ):
                raise ValueError("Resume rollout size does not match the checkpoint")
        if model.policy.features_extractor.mode != args.mode:
            raise ValueError("Checkpoint mode does not match --mode")
        actual_learning_rate = float(model.lr_schedule(0.5))
        initial_steps = int(model.num_timesteps)
        target_total_steps = (
            finetune_total_steps(initial_steps, args.steps)
            if args.finetune_from is not None
            else args.steps
        )
        if initial_steps > target_total_steps:
            raise ValueError("Resume checkpoint already exceeds the requested total steps")
        code_commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=REPO, text=True
        ).strip()
        train_sha256 = hashlib.sha256(train_file.read_bytes()).hexdigest()
        validation_sha256 = hashlib.sha256(validation_file.read_bytes()).hexdigest()
        fine_tuning = None
        if args.finetune_from is not None:
            parent = args.finetune_from.resolve()
            fine_tuning = {
                "parent_model": str(parent),
                "parent_steps": initial_steps,
                "parent_weight_sha256": hashlib.sha256(parent.read_bytes()).hexdigest(),
                "checkpoint_origin": initial_steps,
                "additional_steps_target": args.steps,
            }
        elif previous_config.get("fine_tuning") is not None:
            fine_tuning = dict(previous_config["fine_tuning"])
            if fine_tuning.get("train_file_sha256") not in {None, train_sha256}:
                raise ValueError("Resume training file differs from the fine-tuning lineage")
        checkpoint_origin = (
            int(fine_tuning["checkpoint_origin"])
            if fine_tuning is not None
            else int(previous_config.get("checkpoint_origin", 0))
        )
        if fine_tuning is not None:
            fine_tuning.update(
                learning_rate=actual_learning_rate,
                train_file=str(train_file.resolve()),
                train_file_sha256=train_sha256,
                validation_file=str(validation_file.resolve()),
                validation_file_sha256=validation_sha256,
                code_commit=code_commit,
                final_steps=initial_steps,
                actual_additional_steps=initial_steps
                - int(fine_tuning["parent_steps"]),
            )
        checkpoint = FusionCheckpointCallback(
            run_dir,
            args.num_envs,
            interval=args.checkpoint_interval,
            origin=checkpoint_origin,
        )
        episode_evidence = FusionEpisodeEvidenceCallback(run_dir, load_tasks(train_file))
        model.set_logger(configure(str(run_dir / "evidence"), ["stdout", "json"]))
        config = {
            "mode": args.mode,
            "seed": args.seed,
            "train_file": str(train_file),
            "validation_file": str(validation_file),
            "train_file_sha256": train_sha256,
            "validation_file_sha256": validation_sha256,
            "steps": args.steps,
            "target_total_steps": target_total_steps,
            "num_envs": args.num_envs,
            "n_steps_per_env": model.n_steps,
            "rollout_size": model.n_steps * model.n_envs,
            "batch_size": model.batch_size,
            "n_epochs": model.n_epochs,
            "learning_rate": actual_learning_rate,
            "checkpoint_interval": args.checkpoint_interval,
            "checkpoint_origin": checkpoint_origin,
            "parent_model": fine_tuning["parent_model"] if fine_tuning else None,
            "parent_steps": fine_tuning["parent_steps"] if fine_tuning else None,
            "parent_weight_sha256": (
                fine_tuning["parent_weight_sha256"] if fine_tuning else None
            ),
            "additional_steps_target": (
                fine_tuning["additional_steps_target"] if fine_tuning else None
            ),
            "fine_tuning": fine_tuning,
            "resume": str(args.resume) if args.resume else None,
            "finetune_from": str(args.finetune_from) if args.finetune_from else None,
            "initial_steps": initial_steps,
            "final_steps": initial_steps,
            "policy_net_arch": [128, 128],
            "policy_device": args.policy_device,
            "sb3_version": sb3.__version__,
            "code_commit": code_commit,
        }
        config_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
        initial_ppo_updates = int(model._n_updates)
        started = time.perf_counter()
        if initial_steps < target_total_steps:
            learn_steps = (
                args.steps
                if args.finetune_from is not None
                else learning_timesteps(
                    target_total_steps, initial_steps, resume=args.resume is not None
                )
            )
            try:
                model.learn(
                    total_timesteps=learn_steps,
                    reset_num_timesteps=args.resume is None and args.finetune_from is None,
                    callback=[checkpoint, episode_evidence],
                )
            except Exception:
                import traceback

                traceback.print_exc()
                sys.stderr.flush()
                raise
            flush_ppo_training_metrics(model, update_origin=initial_ppo_updates)
        elapsed = time.perf_counter() - started
        if model.num_timesteps != target_total_steps:
            raise RuntimeError(
                f"PPO stopped at {model.num_timesteps}, expected {target_total_steps}"
            )
        latest = run_dir / "latest.zip"
        model.save(str(latest))
        best = run_dir / "best.zip"
        if fine_tuning is None:
            model.save(str(best))
        else:
            fine_tuning["actual_additional_steps"] = int(model.num_timesteps) - int(
                fine_tuning["parent_steps"]
            )
            fine_tuning["final_steps"] = int(model.num_timesteps)
            if fine_tuning["actual_additional_steps"] != fine_tuning[
                "additional_steps_target"
            ]:
                raise RuntimeError("Fine-tuning did not complete its additional-step budget")
        short_training = args.steps <= 4096
        formal_completed = not short_training and model.num_timesteps == target_total_steps
        manifest = write_model_manifest(
            run_dir,
            latest if fine_tuning is not None else best,
            args.mode,
            code_commit,
            short_training=short_training,
            formal_training_completed=formal_completed,
            fine_tuning=fine_tuning,
        )
        completed_delta = int(model.num_timesteps) - initial_steps
        episode_count = validate_episode_jsonl(run_dir / "evidence/episodes.jsonl")
        throughput = {
            "mode": args.mode,
            "steps": int(model.num_timesteps),
            "target_steps": target_total_steps,
            "requested_steps": args.steps,
            "resumed_from_steps": initial_steps,
            "steps_this_run": completed_delta,
            "episodes_recorded": episode_count,
            "ppo_updates_this_run": int(model._n_updates) - initial_ppo_updates,
            "ppo_iterations_this_run": (
                int(model._n_updates) - initial_ppo_updates
            )
            // int(model.n_epochs),
            "num_envs": args.num_envs,
            "elapsed_s": elapsed,
            "env_steps_per_wall_s": completed_delta / elapsed if elapsed > 0 else 0.0,
            "short_training": short_training,
            "formal_training_completed": formal_completed,
            "test_split_accessed": False,
        }
        config.update(
            final_steps=int(model.num_timesteps),
            fine_tuning=fine_tuning,
            manifest=str(manifest),
        )
        if fine_tuning is not None:
            config.update(fine_tuning)
        (run_dir / "throughput.json").write_text(
            json.dumps(throughput, indent=2) + "\n", encoding="utf-8"
        )
        config_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
        event = "FUSION_TRAIN_SMOKE_DONE" if short_training else "FUSION_TRAIN_DONE"
        print(f"{event} {json.dumps(throughput)}", flush=True)
        env.close()
    finally:
        simulation_app.close()


if __name__ == "__main__":
    main()
