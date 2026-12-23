"""Replay frozen development cases and inspect the policy's actual input and output."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np


def measured_box_pixels(depth, intrinsic, position, rotation, center, size):
    """Match measured image-plane depth to the visible surface of the box."""
    import torch

    from office_nav.fusion.geometry import ray_aabb_distances

    n, height, width = depth.shape
    y, x = torch.meshgrid(torch.arange(height, device=depth.device) + .5,
                          torch.arange(width, device=depth.device) + .5, indexing="ij")
    u = (x.flatten() - intrinsic[:, 0, 2, None]) / intrinsic[:, 0, 0, None]
    v = (y.flatten() - intrinsic[:, 1, 2, None]) / intrinsic[:, 1, 1, None]
    rays = torch.stack((u, v, torch.ones_like(u)), dim=-1) @ rotation.transpose(-1, -2)
    surface = ray_aabb_distances(position[:, None], rays, center, size).reshape(n, height, width)
    projected = torch.isfinite(surface) & (surface >= .05) & (surface <= 12.)
    measured = projected & torch.isfinite(depth) & ((surface - depth).abs() <= .035)
    return projected, measured


def inspect_box(raw, chassis):
    from isaaclab.utils.math import (combine_frame_transforms, convert_camera_frame_orientation_convention,
                                    matrix_from_quat, quat_apply)
    from office_nav.fusion.geometry import ray_aabb_distances

    camera = raw.camera.data
    depth = camera.output["depth"][..., 0]
    link_position = raw.robot.data.body_link_pos_w[:, chassis]
    link_rotation = raw.robot.data.body_link_quat_w[:, chassis]
    offset = raw.camera.cfg.offset
    # The tiled sensor's cached pose is initialized once in this Isaac Lab build.
    position, orientation = combine_frame_transforms(link_position, link_rotation,
                                                     link_position.new_tensor(offset.pos).expand_as(link_position),
                                                     link_rotation.new_tensor(offset.rot).expand_as(link_rotation))
    rotation = matrix_from_quat(convert_camera_frame_orientation_convention(orientation, origin=offset.convention,
                                                                            target="ros"))
    center = raw._obstacle_center + raw.scene.env_origins
    projected, measured = measured_box_pixels(depth, camera.intrinsic_matrices, position, rotation,
                                             center, raw._obstacle_size)
    scan = raw.lidar.data
    quat = scan.quat_w.repeat(1, raw.lidar.num_rays)
    starts = quat_apply(quat, raw.lidar.ray_starts) + scan.pos_w[:, None]
    directions = quat_apply(quat, raw.lidar.ray_directions)
    hits = ray_aabb_distances(starts, directions, center, raw._obstacle_size, raw._obstacle_active)
    latest = raw.lidar_history.normalized()[:, -1] * raw._fusion.depth_max_m
    visible_rays = ((hits - latest).abs() < .01).sum(dim=1)
    clearance = raw._clearances(raw._local_xy())[1]
    return tuple(value.cpu().numpy() for value in (depth, projected, measured, visible_rays, clearance, position))


def predict_with_invalid_depth(model, observation, slots, mask):
    partial = {key: value[slots].copy() for key, value in observation.items()}
    depth = partial["depth_history"]
    depth[:, :, 0][mask] = 1.
    depth[:, :, 1][mask] = 0.
    return model.predict(partial, deterministic=True)[0]


def probe(args, env, checkpoints, tasks, trace):
    from isaaclab_ext.train_randomized_fusion import episode_row, replay_batches

    raw = env.unwrapped
    samples, episodes = {}, []
    is_box = args.suite == "box"
    chassis = raw.robot.body_names.index("chassis") if is_box else None
    pre_fields = ("actual_linear_mps", "actual_angular_rad_s", "hold_s", "x_m", "y_m", "yaw_rad",
                  "position_error_m", "heading_error_rad", "target_left_wheel_rad_s", "target_right_wheel_rad_s")
    for label, model in checkpoints.items():
        raw.cfg.continuous_final_bearing = getattr(model, "continuous_final_bearing", False)
        for batch, active in replay_batches(tasks, raw.scenarios.slot_layouts):
            raw.cfg.fixed_task_index = batch
            obs = env.reset()
            mask_history = None
            captured = set()
            remaining = dict(active)
            for tick in range(max(tasks[index]["max_steps"] for index in active.values()) + 2):
                action, _ = model.predict(obs, deterministic=True)
                current_state = obs["state"].copy()
                extra = {slot: {} for slot in remaining}
                if args.inspect_route:
                    xy = raw._local_xy()
                    cart, _, wall = raw._clearances(xy)
                    wall = wall.cpu().numpy()
                    pose = xy.cpu().numpy()
                    targets = raw._active_goal.cpu().numpy()
                    progress = raw._route_progress.cpu().numpy()
                    if args.suite == "wait":
                        cart_clearance = cart.cpu().numpy()
                        cart_centers = raw._cart_center[:, :2].cpu().numpy()
                    for slot in remaining:
                        extra[slot].update(xy_before=pose[slot].tolist(), target_xy=targets[slot].tolist(),
                                           route_progress_m=float(progress[slot]), wall_clearance_m=float(wall[slot]))
                        if args.suite == "wait":
                            extra[slot].update(cart_xy=cart_centers[slot].tolist(),
                                               cart_clearance_m=float(cart_clearance[slot]))
                if is_box:
                    depth, projected, mask, lidar, clearance, camera_position = inspect_box(raw, chassis)
                    mask_history = (np.repeat(mask[:, None], obs["depth_history"].shape[1], axis=1)
                                    if mask_history is None else np.concatenate((mask_history[:, 1:], mask[:, None]), axis=1))
                    slots = [slot for slot in remaining if clearance[slot] <= 1.5 and mask_history[slot].sum() >= 20]
                    if slots:
                        masked = predict_with_invalid_depth(model, obs, slots, mask_history[slots])
                        for slot, alternative in zip(slots, masked, strict=True):
                            extra[slot]["action_box_masked"] = alternative.tolist()
                    for slot, index in remaining.items():
                        visible = int(mask[slot].sum())
                        extra[slot].update(projected_pixels=int(projected[slot].sum()), depth_box_pixels=visible,
                                           lidar_box_rays=int(lidar[slot]), box_clearance_m=float(clearance[slot]),
                                           camera_position_w=camera_position[slot].tolist())
                        if visible >= 20 and clearance[slot] < 1.5:
                            for name, condition in (("first", True), ("close", clearance[slot] <= .35)):
                                key = f"{label}.{tasks[index]['id']}.{name}"
                                if condition and key not in captured:
                                    samples[f"{key}.depth"] = depth[slot].copy()
                                    samples[f"{key}.matched"] = mask[slot].copy()
                                    extra[slot][f"snapshot_{name}"] = key
                                    captured.add(key)
                elif args.suite == "stop":
                    slots = [slot for slot in remaining if current_state[slot, 0] <= .05 / 12.05]
                    if slots:
                        trial = {key: val[slots].copy() for key, val in obs.items()}
                        trial["state"][:, 3] *= -1
                        mirrored, _ = model.predict(trial, deterministic=True)
                        trial["state"][:, 3] *= -1
                        trial["state"][:, 7:9] = 0.
                        blank_previous, _ = model.predict(trial, deterministic=True)
                        for slot, yaw, previous in zip(slots, mirrored, blank_previous, strict=True):
                            extra[slot].update(action_mirrored_goal_yaw=yaw.tolist(),
                                               action_zero_previous_wheels=previous.tolist())
                obs, _, done, infos = env.step(action)
                for slot, index in tuple(remaining.items()):
                    info = infos[slot]
                    if info["task_index"] != index:
                        raise RuntimeError("Probe observed the wrong fixed task")
                    trace.write(json.dumps({
                        "model": label, "id": tasks[index]["id"], "tick": tick + 1,
                        "state_before": current_state[slot].tolist(), "action": action[slot].tolist(),
                        **extra[slot], **{key: float(info[key]) for key in pre_fields},
                        **{key: bool(info[key]) for key in ("success", "collision", "timeout", "stopped")},
                    }, allow_nan=False) + "\n")
                    if done[slot]:
                        episodes.append({"model": label, **episode_row(info, tasks)})
                        del remaining[slot]
                if not remaining:
                    break
            if remaining:
                raise RuntimeError("A frozen probe case did not terminate")
            trace.flush()
        print(f"Probed {label}: {len(tasks)} fixed {args.suite} cases", flush=True)
    if samples:
        np.savez_compressed(args.out / "depth-samples.npz", **samples)
    return episodes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=("stop", "box", "wait"), required=True)
    parser.add_argument("--bank", type=Path, required=True)
    parser.add_argument("--model", type=Path, action="append", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--num-envs", type=int, default=30)
    parser.add_argument("--official-start", action="store_true", help="Run the acceptance smoke and load one checkpoint")
    parser.add_argument("--inspect-route", action="store_true", help="Record the current static subgoal and wall clearance")
    from isaaclab.app import AppLauncher

    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from office_nav.fusion.randomized_tasks import read_bank

    tasks = read_bank(args.bank, expected_split="validation")["tasks"]
    if args.suite == "box" and any(task["family"] != "box" or not task["obstacle"] for task in tasks):
        parser.error("The box probe requires an obstacle in every case")
    if args.suite == "stop" and any(task["family"] != "stop" for task in tasks):
        parser.error("The stop probe requires unobstructed termination cases")
    if args.suite == "wait" and any(task["family"] != "cart" or not task["cart"] for task in tasks):
        parser.error("The wait probe requires a cart in every case")
    labels = [f"{path.parent.name}@{path.stem}" for path in args.model]
    if len(set(labels)) != len(labels):
        parser.error("Model labels must be unique")
    if args.official_start and len(labels) != 1:
        parser.error("The acceptance startup uses one checkpoint per simulator process")
    args.out.mkdir(parents=True, exist_ok=False)
    app = AppLauncher(args).app
    env = None
    try:
        from stable_baselines3 import PPO

        from isaaclab_ext.fusion_sb3 import JointFusionVecEnvWrapper
        from isaaclab_ext.office_fusion_env_impl import OfficeFusionEnv, OfficeFusionEnvCfg
        from isaaclab_ext.train_randomized_fusion import file_hash, smoke_environment

        cfg = OfficeFusionEnvCfg()
        cfg.sim.device = args.device
        cfg.scene.num_envs = args.num_envs
        cfg.scene.camera.data_types = ["depth"]
        cfg.seed = 1
        cfg.task_file = str(args.bank)
        cfg.randomized_split = "validation"
        cfg.goal_mode = "final" if args.suite == "stop" else "guided"
        env = JointFusionVecEnvWrapper(OfficeFusionEnv(cfg=cfg, render_mode=None))
        smoke = smoke_environment(env) if args.official_start else None
        models = {label: PPO.load(path, env=env if args.official_start else None, device="cuda")
                  for label, path in zip(labels, args.model, strict=True)}
        with (args.out / "trace.jsonl").open("w", encoding="utf-8") as trace:
            episodes = probe(args, env, models, tasks, trace)
        result = {
            "bank_sha256": file_hash(args.bank), "models": {label: file_hash(path) for label, path in
                                                             zip(labels, args.model, strict=True)},
            "acceptance_startup": smoke, "episodes": episodes,
        }
        (args.out / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    finally:
        if env is not None:
            env.close()
        app.close()


if __name__ == "__main__":
    main()
