"""Collect successful stop demonstrations and parent-policy retention on training layouts."""

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import sys
import traceback

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def retention_indices(tasks, per_group, seed):
    groups = defaultdict(list)
    for index, task in enumerate(tasks):
        if task["family"] != "stop":
            groups[task["layout_id"], task["family"], bool(task.get("requires_clearance_window"))].append(index)
    rng = np.random.default_rng(seed)
    return sorted(index for group, indices in groups.items()
                  for index in rng.permutation(indices)[:per_group * (2 if group[-1] else 1)].tolist())


def collect(args, env, model, tasks, indices, student=None, *, reference_policy=False):
    import torch
    from isaaclab_ext.train_randomized_fusion import episode_row, replay_batches
    from office_nav.fusion.box_imitation import BoxPathReference, needs_box_recovery, needs_wall_turn_recovery
    from office_nav.fusion.contract import SuccessConfig
    from office_nav.fusion.stop_imitation import (
        REFERENCE_ALIGNMENT_M, cache_sensor_features, fit_action_mean, goal_distance_m, stop_reference_action,
    )

    reference = args.kind == "reference"
    analytic_reference = reference and not reference_policy
    safe_arrival_only = args.require_safe_arrival
    wait_for_stall = getattr(args, "roll_in_to_stall", False)
    use_box_path = getattr(args, "box_path_reference", False)
    wait_for_box = getattr(args, "box_roll_in", False)
    wait_for_wall = getattr(args, "wall_turn_roll_in", False)
    box_focus_m = getattr(args, "box_focus_m", 0.)
    infer_reference = not analytic_reference and not use_box_path
    success_limits = SuccessConfig()
    max_yaw_error = math.radians(success_limits.yaw_deg)
    alignment_m = getattr(args, "reference_align_m", REFERENCE_ALIGNMENT_M)
    raw = env.unwrapped
    policy = model.policy
    encoder = policy.features_extractor
    policy.set_training_mode(False)
    if student is not None:
        student.policy.set_training_mode(False)
    prefixes = [8, 24, 48] if reference else [10, 25, 45]
    rollin_lengths = np.random.default_rng(args.seed + 19).choice(prefixes, size=len(tasks))
    samples = []
    results = []
    for batch, slots in replay_batches(tasks, raw.scenarios.slot_layouts, indices):
        raw.cfg.fixed_task_index = batch
        obs = env.reset()
        box_reference = None
        if use_box_path:
            box_reference = BoxPathReference([tasks[index]["open_route_xy"] for index in batch],
                                             [math.radians(tasks[index]["goal_yaw_deg"]) for index in batch])
        trajectories = {slot: [] for slot in slots}
        nearest = dict.fromkeys(slots, float("inf"))
        active = set(slots)
        rollin = rollin_lengths[list(batch)] if student is not None else np.zeros(env.num_envs, dtype=int)
        if wait_for_stall or wait_for_box or wait_for_wall:
            rollin.fill(args.max_ticks)
        wall_triggers = {}
        stalled_ticks = np.zeros(env.num_envs, dtype=int)
        previous_alignment = np.full(env.num_envs, -1, dtype=np.int8)
        mode_changes = np.zeros(env.num_envs, dtype=int)
        for tick in range(args.max_ticks):
            state = obs["state"]
            sample = tick % args.stride == 0
            using_student = tick < rollin
            if sample or infer_reference or using_student.any():
                with torch.inference_mode():
                    inputs = policy.obs_to_tensor(obs)[0]
                    cached = cache_sensor_features(encoder, inputs)
                    if infer_reference:
                        mean = fit_action_mean(policy, cached, inputs["state"]).cpu().numpy()
                if sample:
                    features = cached.cpu().numpy()
            if analytic_reference:
                mean = stop_reference_action(state, minimum_turn=args.minimum_turn, alignment_distance_m=alignment_m)
                if wait_for_stall:
                    aligning = goal_distance_m(state) <= alignment_m
                    driving_reference = ~using_student
                    mode_changes += driving_reference & (previous_alignment >= 0) & (aligning != previous_alignment)
                    previous_alignment[driving_reference] = aligning[driving_reference]
            if box_reference is not None:
                position = raw._local_xy()
                xy = position.cpu().numpy()
                heading = raw.robot.data.heading_w.cpu().numpy()
                mean = box_reference.actions(xy, heading)
                if wait_for_box or box_focus_m or wait_for_wall:
                    _, obstacle, wall = raw._clearances(position)
                    if wait_for_box or box_focus_m:
                        box_clearance = obstacle.cpu().numpy()
                    if wait_for_wall:
                        wall_clearance = wall.cpu().numpy()
            targets = np.clip(mean, -1.0, 1.0)
            actions = targets.copy()
            if using_student.any():
                with torch.inference_mode():
                    driving = fit_action_mean(student.policy, cached, inputs["state"]).cpu().numpy()
                if wait_for_box:
                    switch = using_student & needs_box_recovery(box_clearance, targets, driving)
                    rollin[switch] = tick
                    using_student[switch] = False
                if wait_for_wall and tick >= 12:
                    switch = using_student & needs_wall_turn_recovery(wall_clearance, state, driving)
                    rollin[switch] = tick
                    using_student[switch] = False
                    for slot in np.flatnonzero(switch):
                        wall_triggers[slot] = {"tick": tick, "wall_clearance_m": float(wall_clearance[slot]),
                                               "lookahead_bearing_rad": float(np.arctan2(state[slot, 1], state[slot, 2])),
                                               "student_action": driving[slot].tolist(), "reference_action": targets[slot].tolist()}
                actions[using_student] = np.clip(driving[using_student], -1., 1.)
            previous_state = state.copy()
            obs, _, done, infos = env.step(actions)
            for slot in sorted(active):
                task = tasks[slots[slot]]
                info = infos[slot]
                if int(info["task_index"]) != slots[slot]:
                    raise RuntimeError("Training capture changed its fixed scenario")
                if safe_arrival_only and not info["collision"]:
                    nearest[slot] = min(nearest[slot], float(info["position_error_m"]))
                if wait_for_stall and using_student[slot] and not done[slot]:
                    stalled = (info["stopped"] and info["position_error_m"] <= success_limits.position_m
                               and abs(info["heading_error_rad"]) > max_yaw_error)
                    stalled_ticks[slot] = stalled_ticks[slot] + 1 if stalled else 0
                    if stalled_ticks[slot] == 5:
                        rollin[slot] = tick + 1
                outside_terminal = previous_state[slot, 9] == 0 or goal_distance_m(previous_state[slot]) >= .40
                in_sample_region = not box_focus_m or box_clearance[slot] <= box_focus_m
                if (sample and in_sample_region and (not using_student[slot] or safe_arrival_only)
                        and (reference or outside_terminal)):
                    trajectories[slot].append((
                        previous_state[slot].copy(), features[slot].copy(), targets[slot].copy(),
                        bool(reference and info["hold_s"] > 0.0), task["id"], tick, actions[slot].copy(),
                    ))
                if done[slot]:
                    row = episode_row(info, tasks)
                    keep = not reference or (info["success"] and not info["collision"])
                    if safe_arrival_only:
                        keep = not info["collision"] and nearest[slot] <= .30
                        row.update(safe_arrival=keep, roll_in_ticks=int(rollin[slot]),
                                   min_goal_distance_m=nearest[slot] if np.isfinite(nearest[slot]) else None)
                    if wait_for_stall:
                        row.update(roll_in_ticks=int(min(rollin[slot], tick + 1)),
                                   stall_detected=bool(rollin[slot] < args.max_ticks),
                                   reference_mode_changes=int(mode_changes[slot]))
                    if wait_for_box:
                        row.update(roll_in_ticks=int(min(rollin[slot], tick + 1)),
                                   box_correction_triggered=bool(rollin[slot] < args.max_ticks))
                    if wait_for_wall:
                        row["wall_turn_trigger"] = wall_triggers.get(slot)
                        keep = keep and slot in wall_triggers
                        if keep:
                            trajectories[slot] = [sample for sample in trajectories[slot] if sample[5] >= rollin[slot] - 12]
                    row["retained_samples"] = len(trajectories[slot]) if keep else 0
                    results.append(row)
                    if keep:
                        samples.extend(trajectories[slot])
                    active.remove(slot)
            if not active:
                break
        if active and reference:
            raise RuntimeError("Reference capture did not cover the task deadlines")
        if not reference:
            for slot in sorted(active):
                if not safe_arrival_only:
                    samples.extend(trajectories[slot])
                task = tasks[slots[slot]]
                results.append({
                    "task_id": task["id"], "layout_id": task["layout_id"], "family": task["family"],
                    "requires_clearance_window": bool(task.get("requires_clearance_window")),
                    "capped_at_steps": args.max_ticks,
                    "retained_samples": 0 if safe_arrival_only else len(trajectories[slot]),
                })
        print("STOP_IMITATION_CAPTURE", args.kind, len(results), len(samples), flush=True)
    return samples, results


def main():
    from isaaclab.app import AppLauncher
    from office_nav.fusion.contract import SuccessConfig
    from office_nav.fusion.randomized_tasks import read_bank
    from office_nav.fusion.release import sha256_file, write_json_atomic
    from office_nav.fusion.stop_imitation import REFERENCE_ALIGNMENT_M

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kind", choices=("reference", "retention"), required=True)
    parser.add_argument("--bank", type=Path, required=True)
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--num-envs", type=int, default=64)
    parser.add_argument("--max-ticks", type=int, default=160)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--per-group", type=int, default=10)
    parser.add_argument("--seed", type=int, default=410)
    parser.add_argument("--roll-in", type=Path)
    parser.add_argument("--roll-in-to-stall", action="store_true")
    parser.add_argument("--retention-policy", type=Path)
    parser.add_argument("--reference-policy", type=Path)
    parser.add_argument("--require-safe-arrival", action="store_true")
    parser.add_argument("--box-path-reference", action="store_true")
    parser.add_argument("--box-roll-in", action="store_true")
    parser.add_argument("--wall-turn-roll-in", action="store_true", help="Collect corrections for fast turns near walls")
    parser.add_argument("--paired-box", action="store_true", help="Capture all matched placements by maneuver phase")
    parser.add_argument("--box-focus-m", type=float, default=0.)
    parser.add_argument("--minimum-turn", type=float, default=0.)
    parser.add_argument("--reference-align-m", type=float, default=REFERENCE_ALIGNMENT_M)
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    if min(args.num_envs, args.max_ticks, args.stride, args.per_group) < 1:
        parser.error("Capture limits must be positive")
    if not 0. <= args.minimum_turn <= .6:
        parser.error("Minimum turn must be between 0 and 0.6 rad/s")
    if not 0. < args.reference_align_m <= SuccessConfig().position_m:
        parser.error("Reference alignment distance must be within the position tolerance")
    if args.reference_align_m != REFERENCE_ALIGNMENT_M and (args.kind != "reference" or args.reference_policy):
        parser.error("Reference alignment distance applies only to analytical stop demonstrations")
    if args.kind != "reference" and args.roll_in is not None and not args.require_safe_arrival:
        parser.error("Retention roll-in requires a verified safe arrival")
    if args.roll_in_to_stall and (args.kind != "reference" or args.roll_in is None):
        parser.error("Stall-triggered correction requires a student checkpoint on stop tasks")
    if args.retention_policy is not None and args.kind != "retention":
        parser.error("A separate retention policy requires retention capture")
    if args.reference_policy is not None and (args.kind != "reference" or args.roll_in is not None or args.minimum_turn):
        parser.error("A reference checkpoint replaces the analytical controller and its roll-in")
    if args.box_path_reference and (not args.require_safe_arrival or args.retention_policy is not None
                                    or (args.roll_in is not None and not (args.box_roll_in or args.wall_turn_roll_in))):
        parser.error("A geometric box reference requires safe-arrival capture with a geometric route")
    if args.box_roll_in and (not args.box_path_reference or args.roll_in is None):
        parser.error("Box-triggered correction requires the geometric reference and a student checkpoint")
    if args.wall_turn_roll_in and (not args.box_path_reference or args.roll_in is None or args.box_roll_in
                                   or args.box_focus_m or args.paired_box):
        parser.error("Wall turn capture requires a student and an unobstructed geometric reference")
    if not math.isfinite(args.box_focus_m) or args.box_focus_m < 0. or (args.box_focus_m and not args.box_path_reference):
        parser.error("The box replay distance requires a finite nonnegative radius and a geometric box reference")
    bank = read_bank(args.bank, expected_split="train")
    tasks = bank["tasks"]
    if args.kind == "reference" and any(task["family"] != "stop" or task["cart"] or task["obstacle"] for task in tasks):
        parser.error("Reference demonstrations require unobstructed stop tasks")
    if args.require_safe_arrival:
        family = "route" if args.wall_turn_roll_in else "box"
        if args.kind != "retention" or any(task["family"] != family for task in tasks):
            parser.error(f"Safe-arrival replay requires a {family} training manifest")
    if args.wall_turn_roll_in and any(task["obstacle"] or task["cart"] for task in tasks):
        parser.error("Wall turn capture excludes movable obstacles")
    if args.paired_box and (not args.box_path_reference or args.roll_in or args.box_focus_m
                            or any("pair_id" not in task or not task["pass_side"] for task in tasks)):
        parser.error("Paired capture requires a matched box bank and the full geometric reference")
    indices = (list(range(len(tasks))) if args.kind == "reference" or args.paired_box
               else retention_indices(tasks, args.per_group, args.seed))
    if not indices:
        parser.error("The manifest yielded no training tasks")

    args.out.mkdir(parents=True, exist_ok=False)
    app = AppLauncher(args).app
    env = None
    try:
        from stable_baselines3 import PPO
        from isaaclab_ext.fusion_sb3 import JointFusionVecEnvWrapper
        from isaaclab_ext.office_fusion_env_impl import OfficeFusionEnv, OfficeFusionEnvCfg
        from office_nav.fusion.stop_imitation import same_sensor_weights

        model = PPO.load(args.parent, device=args.device)
        cfg = OfficeFusionEnvCfg()
        cfg.sim.device = args.device
        cfg.scene.num_envs = args.num_envs
        cfg.scene.camera.data_types = ["depth"]
        cfg.seed = args.seed
        cfg.task_file = str(args.bank)
        cfg.randomized_split = "train"
        cfg.goal_mode = "final" if args.kind == "reference" else "guided"
        cfg.continuous_final_bearing = getattr(model, "continuous_final_bearing", False)
        student = None if args.roll_in is None else PPO.load(args.roll_in, device=args.device)
        if student is not None and (getattr(student, "continuous_final_bearing", False) != cfg.continuous_final_bearing
                                    or not same_sensor_weights(model.policy.features_extractor,
                                                               student.policy.features_extractor)):
            raise ValueError("Roll-in checkpoint must share the captured sensor and goal encoding")
        driving_policy = args.retention_policy or args.reference_policy
        if driving_policy is not None:
            retained = PPO.load(driving_policy, device=args.device)
            if (getattr(retained, "continuous_final_bearing", False) != cfg.continuous_final_bearing
                    or not same_sensor_weights(model.policy.features_extractor, retained.policy.features_extractor)):
                raise ValueError("Capture policy must share the parent sensor and goal encoding")
            model = retained
        env = JointFusionVecEnvWrapper(OfficeFusionEnv(cfg=cfg, render_mode=None))
        if args.paired_box:
            from isaaclab_ext.paired_box_rollout import capture_box_pairs

            samples, rows = capture_box_pairs(args, env, model, tasks, indices)
        else:
            samples, rows = collect(args, env, model, tasks, indices, student,
                                    reference_policy=args.reference_policy is not None)
        if Counter(row["task_id"] for row in rows) != Counter(tasks[index]["id"] for index in indices):
            raise RuntimeError("Capture did not cover the selected training tasks once each")
        write_json_atomic(args.out / "episodes.json", rows)
        if not samples or (args.kind == "reference" and not any(row[3] for row in samples)):
            raise RuntimeError("Missing usable demonstrations or successful dwell frames")
        states, features, actions, dwell, task_ids, ticks, driving = (np.asarray(column) for column in zip(*samples))
        if not all(np.isfinite(column).all() for column in (states, features, actions, driving)):
            raise RuntimeError("Capture contains non-finite policy inputs")
        path = args.out / "replay.npz"
        np.savez_compressed(path, state=states, features=features, action=actions, dwell=dwell, task_id=task_ids,
                            tick=ticks, drive_action=driving)
        write_json_atomic(args.out / "result.json", {
            "split": "train", "kind": args.kind, "bank_sha256": sha256_file(args.bank),
            "parent_sha256": sha256_file(args.parent), "replay_sha256": sha256_file(path),
            "continuous_final_bearing": cfg.continuous_final_bearing, "samples": len(states),
            "dwell_samples": int(dwell.sum()), "cases": len(rows),
            "demonstrated_cases": len(np.unique(task_ids)), "minimum_turn_rad_s": args.minimum_turn,
            "reference_align_m": args.reference_align_m,
            "roll_in_sha256": None if args.roll_in is None else sha256_file(args.roll_in),
            "roll_in_to_stall": args.roll_in_to_stall,
            "retention_policy_sha256": None if args.retention_policy is None else sha256_file(args.retention_policy),
            "reference_policy_sha256": None if args.reference_policy is None else sha256_file(args.reference_policy),
            "require_safe_arrival": args.require_safe_arrival, "seed": args.seed,
            "box_path_reference": args.box_path_reference,
            "box_roll_in": args.box_roll_in, "box_focus_m": args.box_focus_m, "paired_box": args.paired_box,
            "wall_turn_roll_in": args.wall_turn_roll_in,
            "num_envs": args.num_envs, "stride": args.stride, "max_ticks": args.max_ticks,
            "successful_cases": sum(row.get("success", False) for row in rows), "episodes": rows,
        })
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
