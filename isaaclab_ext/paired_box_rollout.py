"""Collect matched training demonstrations and probe held-out box swaps in Isaac Lab."""

from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from office_nav.fusion.box_pairs import local_pair_xy
from office_nav.fusion.contract import ActionContract
from office_nav.fusion.release import sha256_file, write_json_atomic


ACTION = ActionContract()
BOX_PIXELS = 20


def command_speeds(action):
    wheels = np.clip(action, -1., 1.) * ACTION.wheel_radius_m * ACTION.max_wheel_rad_s
    return (wheels[..., 0] + wheels[..., 1]) / 2, (wheels[..., 1] - wheels[..., 0]) / ACTION.wheel_track_m


class Passage:
    def __init__(self, task):
        self.task = task
        self.side = task["pass_side"]
        self.closest_goal = math.dist(task["start_xy"], task["goal_xy"])
        self.min_wall = math.inf
        self.min_box = math.inf
        self.first_seen = None
        self.first_turn = None
        self.sustained_turn = []
        self.crossing_lateral = None
        self.previous = None
        self.phase_ticks = {}

    def observe(self, tick, xy, action, box_clearance, wall_clearance, pixels, lidar_hits, *, eligible_turn=True):
        along, lateral = local_pair_xy(self.task, xy)
        speed, yaw = (float(value) for value in command_speeds(action))
        self.min_box = min(self.min_box, box_clearance)
        self.min_wall = min(self.min_wall, wall_clearance)
        self.closest_goal = min(self.closest_goal, math.dist(xy, self.task["goal_xy"]))
        box_clearance = float(box_clearance) if self.side else None
        if self.side and self.first_seen is None and pixels >= BOX_PIXELS:
            self.first_seen = {"tick": tick, "clearance_m": box_clearance, "lidar_box_rays": int(lidar_hits)}

        if self.previous is not None and self.side:
            prior_along, prior_lateral = self.previous
            if self.crossing_lateral is None and prior_along < 0 <= along:
                fraction = -prior_along / (along - prior_along)
                self.crossing_lateral = prior_lateral + fraction * (lateral - prior_lateral)
            early_steer = (eligible_turn and self.first_seen is not None and along < 0
                           and yaw * self.side >= .14 and (lateral - prior_lateral) * self.side > .001)
            if early_steer:
                self.sustained_turn.append({"tick": tick, "clearance_m": box_clearance,
                                            "linear_mps": speed, "angular_rad_s": yaw})
                if len(self.sustained_turn) == 3 and self.first_turn is None:
                    self.first_turn = self.sustained_turn[0]
            else:
                self.sustained_turn.clear()
        self.previous = along, lateral
        return {"tick": tick, "xy": xy.tolist(), "along_m": along, "lateral_m": lateral,
                "target_linear_mps": speed, "target_angular_rad_s": yaw, "box_clearance_m": box_clearance,
                "wall_clearance_m": float(wall_clearance), "matched_box_pixels": int(pixels)}

    def finish(self, info):
        nearest_goal = min(self.closest_goal, float(info["position_error_m"]))
        same_side = self.crossing_lateral is not None and self.crossing_lateral * self.side > 0
        return {
            "pair_id": self.task["pair_id"], "pass_side": self.side, "variant": self.task["variant"],
            "safe_arrival": bool(not info["collision"] and nearest_goal <= .30),
            "correct_side": bool(same_side),
            "cross_lateral_m": self.crossing_lateral, "min_goal_distance_m": nearest_goal,
            "min_box_clearance_m": float(self.min_box) if self.side else None,
            "min_wall_clearance_m": float(self.min_wall),
            "first_seen": self.first_seen, "first_correct_turn": self.first_turn,
            "phase_ticks": self.phase_ticks,
        }


def pose_and_clearance(raw):
    xy = raw._local_xy()
    _, box, wall = raw._clearances(xy)
    return tuple(value.cpu().numpy() for value in (xy, box, wall, raw.robot.data.heading_w))


def box_visibility(raw, chassis):
    from isaaclab_ext.probe_joint_policy import inspect_box

    _, _, mask, lidar, _, _ = inspect_box(raw, chassis)
    return mask.sum(axis=(1, 2)), lidar


def capture_box_pairs(args, env, model, tasks, indices):
    import torch
    from isaaclab_ext.train_randomized_fusion import episode_row, replay_batches
    from office_nav.fusion.box_imitation import BoxPathReference
    from office_nav.fusion.stop_imitation import cache_sensor_features

    raw = env.unwrapped
    chassis = raw.robot.body_names.index("chassis")
    model.policy.set_training_mode(False)
    samples, episodes = [], []
    with (args.out / "paired-trace.jsonl").open("w", encoding="utf-8") as trace:
        for batch, active in replay_batches(tasks, raw.scenarios.slot_layouts, indices):
            selected = [tasks[index] for index in batch]
            raw.cfg.fixed_task_index = batch
            observation = env.reset()
            teacher = BoxPathReference([task["open_route_xy"] for task in selected],
                                       [math.radians(task["goal_yaw_deg"]) for task in selected])
            passages = {slot: Passage(tasks[index]) for slot, index in active.items()}
            rows = {slot: [] for slot in active}
            phases = {2: "turn", 3: "pass", 4: "return"}
            for tick in range(args.max_ticks):
                xy, box, wall, yaw = pose_and_clearance(raw)
                check_vision = any(passages[slot].first_seen is None for slot in active) and tick < 140
                pixels, lidar = box_visibility(raw, chassis) if check_vision else (
                    np.full(env.num_envs, -1), np.full(env.num_envs, -1))
                action = np.clip(teacher.actions(xy, yaw), -1., 1.)
                sample_slots = []
                for slot, index in active.items():
                    passage = passages[slot]
                    phase = phases.get(teacher.waypoint[slot])
                    row = passage.observe(tick, xy[slot], action[slot], box[slot], wall[slot],
                                          pixels[slot], lidar[slot], eligible_turn=phase == "turn")
                    trace.write(json.dumps({"id": tasks[index]["id"], "phase": phase, **row}, allow_nan=False) + "\n")
                    if (phase and tick % args.stride == 0 and passage.first_seen is not None
                            and passage.closest_goal > .38):
                        sample_slots.append(slot)
                        passage.phase_ticks.setdefault(phase, []).append(tick)
                if sample_slots:
                    part = {key: value[sample_slots] for key, value in observation.items()}
                    with torch.inference_mode():
                        inputs = model.policy.obs_to_tensor(part)[0]
                        features = cache_sensor_features(model.policy.features_extractor, inputs).cpu().numpy()
                    for slot, feature in zip(sample_slots, features, strict=True):
                        rows[slot].append((observation["state"][slot].copy(), feature.copy(), action[slot].copy(),
                                           False, selected[slot]["id"], tick, action[slot].copy()))
                observation, _, done, infos = env.step(action)
                for slot, index in tuple(active.items()):
                    if int(infos[slot]["task_index"]) != index:
                        raise RuntimeError("Demonstration changed its fixed scenario")
                    if not done[slot]:
                        continue
                    outcome = passages[slot].finish(infos[slot])
                    first = outcome["first_seen"]
                    turn = outcome["first_correct_turn"]
                    accepted = bool(outcome["safe_arrival"] and outcome["correct_side"] and first and turn
                                    and first["clearance_m"] >= .65 and turn["tick"] >= first["tick"])
                    episodes.append({**episode_row(infos[slot], tasks), **outcome, "accepted": accepted,
                                     "retained_samples": len(rows[slot]) if accepted else 0})
                    if accepted:
                        samples.extend(rows[slot])
                    del active[slot]
                if not active:
                    break
            if active:
                raise RuntimeError("Capture did not finish all matched tasks")
            trace.flush()
            print("PAIR_CAPTURE", len(episodes), len(samples), flush=True)
    return samples, episodes


def snapshot_features(models, obs, slots):
    import torch
    from office_nav.fusion.stop_imitation import cache_sensor_features

    left, right, empty = slots
    order = [left, right, empty]
    part = {key: np.repeat(value[empty:empty + 1], 3, axis=0) for key, value in obs.items()}
    part["depth_history"] = obs["depth_history"][order].copy()
    wheels = {key: np.clip(model.predict(part, deterministic=True)[0], -1., 1.) for key, model in models.items()}
    model = next(iter(models.values()))
    with torch.inference_mode():
        inputs = model.policy.obs_to_tensor(part)[0]
        features = cache_sensor_features(model.policy.features_extractor, inputs).cpu().numpy()
    # The physical depth frames are also archived. Pool only for the simple offline readout.
    depth = part["depth_history"][:, -1]
    reduced = depth.reshape(3, 2, 12, 10, 16, 10).mean(axis=(3, 5)).reshape(3, -1)
    return wheels, features, reduced, part["depth_history"].astype(np.float16), part["state"][0].copy()


def paired_observation_probe(env, models, tasks, out, *, training=False):
    from isaaclab_ext.train_randomized_fusion import replay_batches
    from office_nav.fusion.box_imitation import BoxPathReference, waypoint_wheel_action

    raw = env.unwrapped
    chassis = raw.robot.body_names.index("chassis")
    thresholds = (1.55, 1.30, 1.05, .85, .68)
    rows, bank, examples = [], {}, []
    for batch, active in replay_batches(tasks, raw.scenarios.slot_layouts):
        selected = [tasks[index] for index in batch]
        groups = {}
        for slot, index in active.items():
            task = tasks[index]
            groups.setdefault(task["pair_id"], {})[task["pass_side"]] = slot
        if any(set(slots) != {-1, 0, 1} for slots in groups.values()):
            raise RuntimeError("All three placements of each diagnostic route must share a batch")
        remaining = {key: list(thresholds) for key in groups}
        raw.cfg.fixed_task_index = batch
        observation = env.reset()
        prefix = BoxPathReference([task["reference_xy"] for task in selected],
                                  [math.radians(task["goal_yaw_deg"]) for task in selected])
        for tick in range(125):
            xy, box, _, yaw = pose_and_clearance(raw)
            pixels, lidar = box_visibility(raw, chassis)
            action = np.clip(prefix.actions(xy, yaw), -1., 1.)
            for key, slots in groups.items():
                left, right, empty = order = [slots[k] for k in (1, -1, 0)]
                action[order] = action[empty]
                clearance = float(max(box[left], box[right]))
                while remaining[key] and clearance < remaining[key][0] - .14:
                    remaining[key].pop(0)
                if not remaining[key] or not remaining[key][0] - .14 <= clearance <= remaining[key][0]:
                    continue
                drift = float(np.max(np.linalg.norm(xy[order] - xy[empty], axis=1)))
                angular_drift = float(np.max(np.abs(np.angle(np.exp(1j * (yaw[order] - yaw[empty]))))))
                wheel_rate_drift = float(np.max(np.abs(observation["state"][order, 5:7]
                                                       - observation["state"][empty, 5:7])))
                if (min(pixels[left], pixels[right]) < BOX_PIXELS or lidar[left] or lidar[right]
                        or drift > .025 or angular_drift > math.radians(2) or wheel_rate_drift > .05):
                    continue
                level = remaining[key].pop(0)
                actions, features, reduced, depth, state = snapshot_features(models, observation, order)
                snap = str(len(rows))
                if training and level <= 1.30:
                    targets = np.asarray([selected[slot]["open_route_xy"][2] for slot in (left, right)])
                    label, _ = waypoint_wheel_action(np.repeat(xy[empty:empty+1], 2, axis=0),
                                                     np.repeat(yaw[empty], 2), targets)
                    label = np.clip(label, -1., 1.)
                    teacher_yaw = command_speeds(label)[1]
                    if teacher_yaw[0] > .18 and teacher_yaw[1] < -.18:
                        examples.append((state, features[:2], label, key, clearance))
                if not training:
                    bank[snap + "_features"] = features
                    bank[snap + "_depth_small"] = reduced
                    bank[snap + "_depth"] = depth
                rows.append({
                    "sample": snap, "pair_id": key, "layout_id": selected[empty]["layout_id"], "tick": tick,
                    "range_bin_m": level, "clearance_m": [float(box[left]), float(box[right])],
                    "box_pixels": [int(pixels[left]), int(pixels[right])], "pose_drift_m": drift,
                    "yaw_drift_deg": math.degrees(angular_drift), "wheel_state_drift": wheel_rate_drift,
                    "actions": {label: {"wheels": values.tolist(),
                                        "linear_mps": command_speeds(values)[0].tolist(),
                                        "angular_rad_s": command_speeds(values)[1].tolist()}
                                for label, values in actions.items()},
                })
            if not any(remaining.values()):
                break
            observation, _, _, _ = env.step(action)
    if training:
        if not examples:
            raise RuntimeError("No aligned training views with opposite reference turns")
        states, features, actions, pairs, clearance = (np.asarray(values) for values in zip(*examples))
        np.savez_compressed(out / "matched-replay.npz", state=states, features=features, action=actions,
                            pair_id=pairs, clearance_m=clearance)
    else:
        np.savez_compressed(out / "paired-observations.npz", **bank)
    return rows, len(examples)


def closed_loop(env, model, tasks, trace):
    from isaaclab_ext.train_randomized_fusion import episode_row, replay_batches

    raw = env.unwrapped
    chassis = raw.robot.body_names.index("chassis")
    episodes = []
    for batch, active in replay_batches(tasks, raw.scenarios.slot_layouts):
        raw.cfg.fixed_task_index = batch
        observation = env.reset()
        passages = {slot: Passage(tasks[index]) for slot, index in active.items()}
        for tick in range(max(tasks[index]["max_steps"] for index in active.values()) + 2):
            xy, box, wall, yaw = pose_and_clearance(raw)
            check_vision = any(passages[slot].side and passages[slot].first_seen is None for slot in active)
            pixels, lidar = box_visibility(raw, chassis) if check_vision else (
                np.full(env.num_envs, -1), np.full(env.num_envs, -1))
            action = np.clip(model.predict(observation, deterministic=True)[0], -1., 1.)
            for slot, index in active.items():
                row = passages[slot].observe(tick, xy[slot], action[slot], box[slot], wall[slot],
                                             pixels[slot], lidar[slot])
                trace.write(json.dumps({"id": tasks[index]["id"], **row}, allow_nan=False) + "\n")
            observation, _, done, infos = env.step(action)
            for slot, index in tuple(active.items()):
                if int(infos[slot]["task_index"]) != index:
                    raise RuntimeError("Closed loop changed its fixed scenario")
                if done[slot]:
                    episodes.append({**episode_row(infos[slot], tasks), **passages[slot].finish(infos[slot])})
                    del active[slot]
            if not active:
                break
        if active:
            raise RuntimeError("Closed loop did not finish all matched tasks")
        trace.flush()
    return episodes


def main():
    from isaaclab.app import AppLauncher
    from office_nav.fusion.randomized_tasks import read_bank

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bank", type=Path, required=True)
    parser.add_argument("--model", type=Path, action="append", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--num-envs", type=int, default=36)
    parser.add_argument("--seed", type=int, default=6131)
    parser.add_argument("--observe-only", action="store_true")
    parser.add_argument("--training-pairs", action="store_true", help="Save aligned geometric labels on the train split")
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    if args.training_pairs and (not args.observe_only or len(args.model) != 1):
        parser.error("Aligned training capture requires observation mode with one encoder checkpoint")
    split = "train" if args.training_pairs else "validation"
    tasks = read_bank(args.bank, expected_split=split)["tasks"]
    if any("pair_id" not in task for task in tasks):
        parser.error("The diagnostic manifest must contain matched box placements")
    labels = [f"{path.parent.name}@{path.stem}" for path in args.model]
    if len(set(labels)) != len(labels) or (not args.observe_only and len(labels) != 1):
        parser.error("Use unique labels for observation probes and one checkpoint per closed-loop process")

    args.out.mkdir(parents=True, exist_ok=False)
    app = AppLauncher(args).app
    env = None
    try:
        from stable_baselines3 import PPO
        from isaaclab_ext.fusion_sb3 import JointFusionVecEnvWrapper
        from isaaclab_ext.office_fusion_env_impl import OfficeFusionEnv, OfficeFusionEnvCfg
        from isaaclab_ext.train_randomized_fusion import smoke_environment

        models = {label: PPO.load(path, device=args.device) for label, path in zip(labels, args.model, strict=True)}
        bearing = {getattr(model, "continuous_final_bearing", False) for model in models.values()}
        if len(bearing) != 1:
            raise ValueError("Matched policies require the same goal encoding")
        cfg = OfficeFusionEnvCfg()
        cfg.sim.device = args.device
        cfg.scene.num_envs = args.num_envs
        cfg.scene.camera.data_types = ["depth"]
        cfg.seed = args.seed
        cfg.task_file = str(args.bank)
        cfg.randomized_split = split
        cfg.goal_mode = "guided"
        continuous = bearing.pop()
        cfg.continuous_final_bearing = continuous
        env = JointFusionVecEnvWrapper(OfficeFusionEnv(cfg=cfg, render_mode=None))
        smoke = smoke_environment(env)
        count = 0
        if args.observe_only:
            rows, count = paired_observation_probe(env, models, tasks, args.out, training=args.training_pairs)
        else:
            with (args.out / "trace.jsonl").open("w", encoding="utf-8") as trace:
                rows = closed_loop(env, next(iter(models.values())), tasks, trace)
            if Counter(row["task_id"] for row in rows) != Counter(task["id"] for task in tasks):
                raise RuntimeError("Closed-loop diagnostic coverage differs from the bank")
        write_json_atomic(args.out / "result.json", {
            "bank_sha256": sha256_file(args.bank), "smoke": smoke, "split": split,
            "models": {label: sha256_file(path) for label, path in zip(labels, args.model, strict=True)},
            "paired_training_samples": count, "continuous_final_bearing": continuous,
            "paired_training_sha256": sha256_file(args.out / "matched-replay.npz") if count else None,
            "observations" if args.observe_only else "episodes": rows,
        })
    finally:
        if env is not None:
            env.close()
        app.close()


if __name__ == "__main__":
    main()
