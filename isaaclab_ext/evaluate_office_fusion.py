"""Evaluate one checkpoint sequentially on a frozen validation split."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path


REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))


def _joint_preflight(args, task_file):
    from office_nav.checks.check_fusion_evaluation import joint_report_identity
    from office_nav.fusion.release import read_joint_checkpoint
    from office_nav.fusion.tasks import load_tasks

    if args.trace_dir is None or args.mode != "depth" or args.seed != 1:
        raise ValueError("Joint evaluation requires depth mode, seed 1 and a trace directory")
    checkpoint = read_joint_checkpoint(args.model)
    root = Path(checkpoint["run_root"]).resolve()
    if not all(path.resolve().is_relative_to(root) for path in (args.model, args.out, args.trace_dir)):
        raise ValueError("Joint evaluation artifacts must belong to the checkpoint run directory")
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()
    if commit != checkpoint["code_commit"]:
        raise ValueError("Joint evaluator and checkpoint code commits differ")
    identity = {
        **joint_report_identity(task_file, checkpoint),
        "depth_ablation": bool(args.depth_ablation),
        "candidate_selection_eligible": not args.depth_ablation,
    }
    tasks = load_tasks(task_file, expected_split="validation")
    role = identity["validation_role"]
    index = args.fixed_task_index
    if role == "dynamic":
        if index is not None or args.append:
            raise ValueError("Joint dynamic validation must run all seven cases in order")
    elif index is None or not 0 <= index < len(tasks) or args.append != (index > 0):
        raise ValueError("Joint V1 and C1 cases must run in order with a fresh environment for each case")
    if args.out.exists() != args.append:
        raise ValueError(f"Joint evaluation output state is inconsistent with --append: {args.out}")
    previous = None
    if args.append:
        previous = json.loads(args.out.read_text(encoding="utf-8"))
        if (
            previous.get("schema_version") != 3 or previous.get("status") != "PASS"
            or previous.get("test_split_accessed") is not False
            or any(previous.get(key) != value for key, value in identity.items())
            or [episode["task_id"] for episode in previous["episodes"]] != [task.id for task in tasks[:index]]
        ):
            raise ValueError("Joint partial evaluation report has incompatible identity or task order")
    return checkpoint, identity, previous


def main():
    from isaaclab.app import AppLauncher

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("lidar", "depth"), required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--task-file", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--policy-device", default="cuda")
    parser.add_argument("--fixed-task-index", type=int)
    parser.add_argument("--append", action="store_true")
    parser.add_argument("--trace-dir", type=Path)
    parser.add_argument("--depth-ablation", action="store_true")
    parser.add_argument("--joint", action="store_true")
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    from office_nav.fusion.release import (
        sha256_file, validate_evaluation_file, validate_joint_evaluation_file, write_json_atomic,
    )

    task_file = (
        validate_joint_evaluation_file(args.task_file) if args.joint else validate_evaluation_file(args.task_file)
    )
    if args.depth_ablation and (
        args.mode != "depth" or "diagnostics" not in args.out.parts
    ):
        raise ValueError("Depth ablation is depth-only and must write under diagnostics/")
    joint = _joint_preflight(args, task_file) if args.joint else None
    app_launcher = AppLauncher(args)
    simulation_app = app_launcher.app

    try:
        import numpy as np
        import torch
        from stable_baselines3 import PPO

        from isaaclab_ext.office_fusion_env_impl import OfficeFusionEnv, OfficeFusionEnvCfg
        from office_nav.fusion.evidence import (
            JOINT_REWARD_COMPONENTS,
            ablate_depth_observation,
            classify_outcome,
            joint_obstacle_evidence,
            summarize_evaluation_episodes,
            validate_episode_row,
            validate_trace_row,
        )
        from office_nav.fusion.tasks import load_tasks

        tasks = load_tasks(task_file)
        if args.fixed_task_index is not None and not 0 <= args.fixed_task_index < len(tasks):
            raise ValueError("Fixed task index is outside the validation split")
        if args.append and args.fixed_task_index is None:
            raise ValueError("Appending requires --fixed-task-index")
        cfg = OfficeFusionEnvCfg()
        cfg.scene.num_envs = 1
        cfg.seed = args.seed
        cfg.task_file = str(task_file)
        cfg.fixed_task_index = args.fixed_task_index if args.fixed_task_index is not None else -1
        cfg.sequential_tasks = args.fixed_task_index is None
        cfg.joint_avoidance = args.joint
        cfg.capture_terminal_depth = args.joint
        env = OfficeFusionEnv(cfg=cfg, render_mode=None)
        model = PPO.load(str(args.model), device=args.policy_device)
        if joint is not None:
            from office_nav.fusion.training import validate_joint_ppo

            validate_joint_ppo(model, joint[0])
        if model.policy.features_extractor.mode != args.mode:
            raise ValueError("Model feature mode does not match --mode")

        observations, _ = env.reset()
        episodes = []
        current_steps = 0
        minimum_clearance = float("inf")
        trace_handle = None
        trace_files = []
        depth_steps = []
        depth_events = []
        depth_frames = []
        depth_masks = []
        episode_return = 0.0
        if args.trace_dir is not None:
            args.trace_dir.mkdir(parents=True, exist_ok=True)
        episode_goal = 1 if args.fixed_task_index is not None else len(tasks)

        def capture_depth(event, step, *, terminal=False):
            if args.trace_dir is None or args.mode != "depth":
                return
            depth = env.joint_terminal_depth[0] if args.joint and terminal else env.camera.data.output["depth"][0]
            raw = depth.detach().cpu().numpy()
            raw = np.squeeze(raw, axis=-1) if raw.ndim == 3 else raw
            if raw.ndim != 2:
                raise ValueError(f"Expected one raw depth frame, got {raw.shape}")
            depth_steps.append(int(step))
            depth_events.append(event)
            depth_frames.append(raw.astype(np.float32, copy=True))
            valid = np.isfinite(raw)
            if args.joint:
                valid &= (raw >= env._fusion.depth_min_m) & (raw <= env._fusion.depth_max_m)
            depth_masks.append(valid)

        while len(episodes) < episode_goal:
            task_index = int(env._task_index[0])
            task = tasks[task_index]
            if current_steps == 0:
                if args.trace_dir is not None:
                    trace_path = args.trace_dir / f"{task.id}.jsonl"
                    trace_handle = trace_path.open("x" if args.joint else "w", encoding="utf-8")
                depth_steps = []
                depth_events = []
                depth_frames = []
                depth_masks = []
                capture_depth("start", 0)
            policy_obs = {
                key: value.detach().cpu().numpy()
                for key, value in observations["policy"].items()
            }
            if args.depth_ablation:
                policy_obs = ablate_depth_observation(policy_obs)
            action, _ = model.predict(policy_obs, deterministic=True)
            action_left, action_right = (float(value) for value in action.reshape(-1))
            tensor_action = torch.as_tensor(action, device=env.device).reshape(1, 2)
            observations, reward, terminated, truncated, extras = env.step(tensor_action)
            current_steps += 1
            clearance = float(extras["clearance_m"][0])
            minimum_clearance = min(minimum_clearance, clearance)
            done = bool((terminated | truncated)[0])
            success = bool(extras["success"][0])
            collision = bool(extras["collision"][0])
            timeout = bool(truncated[0])
            stopped = bool(extras["stopped"][0])
            trace_row = {
                "task_id": task.id,
                "step": current_steps,
                "x_m": float(extras["x_m"][0]),
                "y_m": float(extras["y_m"][0]),
                "yaw_rad": float(extras["yaw_rad"][0]),
                "position_error_m": float(extras["position_error_m"][0]),
                "heading_error_rad": float(extras["heading_error_rad"][0]),
                "action_left": action_left,
                "action_right": action_right,
                "target_left_wheel_rad_s": float(extras["target_left_wheel_rad_s"][0]),
                "target_right_wheel_rad_s": float(extras["target_right_wheel_rad_s"][0]),
                "actual_left_wheel_rad_s": float(extras["actual_left_wheel_rad_s"][0]),
                "actual_right_wheel_rad_s": float(extras["actual_right_wheel_rad_s"][0]),
                "clearance_m": clearance,
                "terminated": bool(terminated[0]),
                "truncated": bool(truncated[0]),
                "success": success,
                "collision": collision,
                "stopped": stopped,
            }
            if args.joint:
                info = {key: value[0] for key, value in extras.items() if isinstance(value, torch.Tensor)}
                trace_row.update(joint_obstacle_evidence(info, trace=True))
                episode_return += float(reward[0])
            validate_trace_row(trace_row, joint=args.joint)
            if trace_handle is not None:
                trace_handle.write(json.dumps(trace_row, allow_nan=False) + "\n")
                trace_handle.flush()
            if clearance < 0.20 and "near_obstacle" not in depth_events:
                capture_depth("near_obstacle", current_steps, terminal=done)
            if (
                abs(action_left - action_right) >= 0.20
                and "large_turn" not in depth_events
            ):
                capture_depth("large_turn", current_steps, terminal=done)
            if args.joint:
                for obstacle in ("cart", "obstacle"):
                    if trace_row[f"{obstacle}_pass_step"] == current_steps:
                        capture_depth(f"{obstacle}_pass", current_steps, terminal=done)
            if not done:
                continue
            capture_depth("terminal", current_steps, terminal=True)
            if collision:
                minimum_clearance = min(minimum_clearance, 0.0)
            position_error = float(extras["position_error_m"][0])
            heading_error = float(extras["heading_error_rad"][0])
            episode_time = current_steps * env.step_dt
            trace_file = None
            depth_file = None
            if trace_handle is not None:
                trace_handle.close()
                trace_handle = None
                trace_file = str(trace_path)
                trace_files.append(trace_file)
            if args.trace_dir is not None and args.mode == "depth":
                depth_path = args.trace_dir / f"{task.id}_depth.npz"
                np.savez_compressed(
                    depth_path,
                    steps=np.asarray(depth_steps, dtype=np.int64),
                    events=np.asarray(depth_events, dtype=np.str_),
                    depth_m=np.stack(depth_frames).astype(np.float32),
                    valid_mask=np.stack(depth_masks).astype(bool),
                )
                depth_file = str(depth_path)
            episodes.append(
                {
                    "task_id": task.id,
                    "family": task.family,
                    "seed": task.seed,
                    "phase": task.phase,
                    "success": success,
                    "collision": collision,
                    "timeout": timeout,
                    "stopped": stopped,
                    "outcome": classify_outcome(success, collision, timeout, stopped),
                    "steps": current_steps,
                    "episode_time_s": episode_time,
                    "completion_time_s": episode_time if success else None,
                    "position_error_m": position_error,
                    "heading_error_deg": math.degrees(heading_error),
                    "min_clearance_m": minimum_clearance,
                    "cart_phase_seconds": float(extras["cart_phase_seconds"][0]),
                    "trace_file": trace_file,
                    "depth_file": depth_file,
                }
            )
            if args.joint:
                episode = episodes[-1]
                obstacle_active = bool(info["obstacle_active"])
                episode.update(
                    joint_obstacle_evidence(info),
                    model_steps=int(model.num_timesteps),
                    episode_return=episode_return,
                    obstacle_center_xyz=info["obstacle_center_xyz"].tolist() if obstacle_active else None,
                    obstacle_size_xyz=info["obstacle_size_xyz"].tolist() if obstacle_active else None,
                    actual_linear_mps=float(info["actual_linear_mps"]),
                    actual_angular_rad_s=float(info["actual_angular_rad_s"]),
                    trace_file_sha256=sha256_file(Path(trace_file)),
                    depth_file_sha256=sha256_file(Path(depth_file)),
                )
                episode.update({f"reward_{name}": float(info[f"reward_{name}"]) for name in JOINT_REWARD_COMPONENTS})
                validate_episode_row(episode, joint=True)
            print(
                "FUSION_EVALUATION_EPISODE "
                + json.dumps(
                    {
                        "task_id": task.id,
                        "success": success,
                        "collision": collision,
                        "timeout": timeout,
                        "steps": current_steps,
                    }
                ),
                flush=True,
            )
            current_steps = 0
            episode_return = 0.0
            minimum_clearance = float("inf")

        weight_sha256 = hashlib.sha256(args.model.read_bytes()).hexdigest()
        metadata = {
            "mode": args.mode,
            "model": str(args.model),
            "weight_sha256": weight_sha256,
            "task_file": str(task_file),
            "seed": args.seed,
        }
        if joint is not None and joint[2] is not None:
            previous = joint[2]
            episodes = previous["episodes"] + episodes
            trace_files = previous["trace_files"] + trace_files
        elif args.append:
            previous = json.loads(args.out.read_text(encoding="utf-8"))
            for key, value in metadata.items():
                if previous[key] != value:
                    raise ValueError(f"Cannot append reports with different {key}")
            episodes = previous["episodes"] + episodes
            trace_files = previous.get("trace_files", []) + trace_files
        actual_ids = [episode["task_id"] for episode in episodes]
        if args.fixed_task_index is None:
            expected_ids = [task.id for task in tasks]
        elif args.joint:
            expected_ids = [task.id for task in tasks[: args.fixed_task_index + 1]]
        else:
            expected_ids = actual_ids
        status = (
            "PASS"
            if actual_ids == expected_ids and len(set(actual_ids)) == len(actual_ids)
            else "FAIL"
        )
        count = len(episodes)
        report = {
            "schema_version": 3 if args.joint else 2,
            "status": status,
            "mode": args.mode,
            "model": str(args.model),
            "model_steps": int(model.num_timesteps),
            "weight_sha256": weight_sha256,
            "task_file": str(task_file),
            "task_count": count,
            "seed": args.seed,
            "test_split_accessed": False,
            "candidate_selection_eligible": not args.depth_ablation,
            "depth_ablation": bool(args.depth_ablation),
            "trace_files": trace_files,
            "episodes": episodes,
            "summary": summarize_evaluation_episodes(episodes),
        }
        if joint is not None:
            report.update(joint[1])
        args.out.parent.mkdir(parents=True, exist_ok=True)
        write_json_atomic(args.out, report)
        print(f"FUSION_EVALUATION_DONE {json.dumps(report['summary'])}", flush=True)
        env.close()
        if status != "PASS":
            raise RuntimeError(f"Evaluation task order mismatch; see {args.out}")
    finally:
        simulation_app.close()


if __name__ == "__main__":
    main()
