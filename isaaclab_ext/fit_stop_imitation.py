"""Fine-tune the existing PPO actor on stop demonstrations and retention replay."""

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch import nn
from stable_baselines3 import PPO

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from office_nav.fusion.contract import ActionContract, SuccessConfig
from office_nav.fusion.release import sha256_file, write_json_atomic
from office_nav.fusion.stop_imitation import (
    REFERENCE_ALIGNMENT_M, fit_action_mean, goal_distance_m, relabel_near_goal, same_sensor_weights,
)


STATE_DISTANCE_SCALE = 100.


def load_replay(directory, kind, parent_sha, continuous, *, task_ids=None):
    path = directory / "replay.npz"
    report = json.loads((directory / "result.json").read_text(encoding="utf-8"))
    if (report["split"] != "train" or report["kind"] != kind or report["parent_sha256"] != parent_sha
            or report["continuous_final_bearing"] != continuous or report["replay_sha256"] != sha256_file(path)):
        raise ValueError(f"Training replay provenance mismatch for {directory}")
    with np.load(path, allow_pickle=False) as replay:
        data = {key: torch.from_numpy(replay[key]) for key in ("state", "features", "action", "dwell")}
        routes = replay["task_id"] if task_ids is not None else None
    size = data["state"].shape[0]
    if (size < 1 or data["state"].shape != (size, 10) or data["features"].shape != (size, 192)
            or data["action"].shape != (size, 2) or data["dwell"].shape != (size,)
            or size != report["samples"] or not all(torch.isfinite(t).all() for t in data.values())):
        raise ValueError(f"Invalid typed-goal replay arrays for {directory}")
    if routes is not None:
        if routes.shape != (size,) or not task_ids or not set(task_ids).issubset(routes):
            raise ValueError(f"Missing selected training tasks in {directory}")
        mask = np.isin(routes, task_ids)
        data = {key: column[mask] for key, column in data.items()}
    return data, report


def wheel_error(delta, *, turn_weight=2.):
    left, right = delta.unbind(dim=1)
    return ((left + right) / 2).square() + turn_weight * ((right - left) / 2).square()


def paired_turn_delta(actions):
    turn = (actions[..., 1] - actions[..., 0]) / 2
    return turn[:, 0] - turn[:, 1]


def paired_turn_loss(predicted, reference):
    return (paired_turn_delta(predicted) - paired_turn_delta(reference)).square().mean()


def load_paired_training(directory, parent_sha, continuous):
    report = json.loads((directory / "result.json").read_text(encoding="utf-8"))
    replay = directory / "matched-replay.npz"
    if (report["split"] != "train" or set(report["models"].values()) != {parent_sha}
            or report["continuous_final_bearing"] != continuous
            or report["paired_training_sha256"] != sha256_file(replay)):
        raise ValueError(f"Invalid matched training provenance for {directory}")
    with np.load(replay, allow_pickle=False) as saved:
        data = {key: torch.from_numpy(saved[key]) for key in ("state", "features", "action")}
    n = report["paired_training_samples"]
    if (n < 1 or data["state"].shape != (n, 10) or data["features"].shape != (n, 2, 192)
            or data["action"].shape != (n, 2, 2) or not all(torch.isfinite(t).all() for t in data.values())):
        raise ValueError(f"Invalid matched training tensors for {directory}")
    return data, report


def predict_paired_actions(policy, replay, selection=slice(None)):
    state = replay["state"][selection].repeat_interleave(2, dim=0)
    features = replay["features"][selection].reshape(-1, 192)
    return fit_action_mean(policy, features, state).reshape(-1, 2, 2)


@torch.no_grad()
def paired_training_metrics(policy, replay):
    predicted = predict_paired_actions(policy, replay).clamp(-1., 1.)
    delta = paired_turn_delta(predicted)
    return {"paired_turn_loss": float(paired_turn_loss(predicted, replay["action"])),
            "paired_turn_delta_median": float(delta.median()),
            "paired_turn_correct_order": int((delta > 0).sum())}


@torch.no_grad()
def fit_metrics(policy, demonstration, retention):
    contract = ActionContract()
    limits = SuccessConfig()
    dwell = demonstration["dwell"].bool()
    mean = fit_action_mean(policy, demonstration["features"][dwell], demonstration["state"][dwell])
    left, right = mean.clamp(-1, 1).unbind(dim=1)
    wheel_scale = contract.wheel_radius_m * contract.max_wheel_rad_s
    linear = (left + right).abs() * wheel_scale / 2
    angular = (right - left).abs() * wheel_scale / contract.wheel_track_m
    predicted = fit_action_mean(policy, retention["features"], retention["state"]).clamp(-1, 1)
    return {
        "dwell_target_linear_median_mps": float(linear.median()),
        "dwell_target_angular_median_rad_s": float(angular.median()),
        "dwell_target_speed_fraction": float(
            ((linear <= limits.stop_linear_mps) & (angular <= limits.stop_angular_rad_s)).float().mean()
        ),
        "retention_mean_abs_delta_rad_s": float(
            (predicted - retention["action"].clamp(-1, 1)).abs().mean() * contract.max_wheel_rad_s
        ),
    }


def save_candidate(model, path, position_weights, reference_features, scaled_state):
    with torch.no_grad():
        expected = fit_action_mean(model.policy, reference_features, scaled_state)
        position_weights[:, 0].mul_(STATE_DISTANCE_SCALE)
    try:
        with torch.no_grad():
            state = scaled_state.clone()
            state[:, 0].div_(STATE_DISTANCE_SCALE)
            torch.testing.assert_close(fit_action_mean(model.policy, reference_features, state), expected)
        pending = path.with_name("." + path.name)
        model.save(pending, exclude=["_last_obs", "_last_original_obs"])
        pending.replace(path)
    finally:
        with torch.no_grad():
            position_weights[:, 0].div_(STATE_DISTANCE_SCALE)


def draw(generator, pool, count):
    return pool[torch.randint(len(pool), (count,), generator=generator)]


def draw_retention(generator, base_size, total_size, count, extra_count):
    if extra_count == 0:
        return torch.randint(total_size, (count,), generator=generator)
    base = torch.randint(base_size, (count - extra_count,), generator=generator)
    extra = torch.randint(base_size, total_size, (extra_count,), generator=generator)
    return torch.cat((base, extra))


@torch.no_grad()
def anchor_replay_actions(policy, replay, count):
    replay["action"][:count] = fit_action_mean(policy, replay["features"][:count], replay["state"][:count])


def widen_actor(model, width, *, seed):
    """Add trainable hidden units while preserving the PPO mean at initialization."""
    policy = model.policy
    extractor = policy.mlp_extractor
    first, activate_first, second, activate_second = extractor.policy_net
    if not isinstance(first, nn.Linear) or not isinstance(second, nn.Linear):
        raise ValueError("Actor widening expects two fully connected hidden layers")
    first_size, second_size = first.out_features, second.out_features
    if first_size == second_size == width:
        return
    if width <= max(first_size, second_size):
        raise ValueError("Requested actor width must preserve all existing hidden units")
    output = policy.action_net
    options = {"device": first.weight.device, "dtype": first.weight.dtype}
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.manual_seed(seed)
        expanded_first = nn.Linear(first.in_features, width, **options)
        expanded_second = nn.Linear(width, width, **options)
        expanded_output = nn.Linear(width, output.out_features, **options)
        expanded_first.weight[:first_size].copy_(first.weight)
        expanded_first.bias[:first_size].copy_(first.bias)
        expanded_second.weight[:second_size].zero_()
        expanded_second.weight[:second_size, :first_size].copy_(second.weight)
        expanded_second.bias[:second_size].copy_(second.bias)
        expanded_output.weight.zero_()
        expanded_output.weight[:, :second_size].copy_(output.weight)
        expanded_output.bias.copy_(output.bias)
    extractor.policy_net = nn.Sequential(expanded_first, activate_first, expanded_second, activate_second)
    extractor.latent_dim_pi = width
    policy.action_net = expanded_output
    critic_sizes = [layer.out_features for layer in extractor.value_net if isinstance(layer, nn.Linear)]
    policy.net_arch = {"pi": [width, width], "vf": critic_sizes}
    model.policy_kwargs = {**model.policy_kwargs, "net_arch": policy.net_arch}
    policy.optimizer = policy.optimizer_class(policy.parameters(), lr=model.lr_schedule(1.), **policy.optimizer_kwargs)


def train(args):
    torch.set_num_threads(args.threads)
    generator = torch.Generator().manual_seed(args.seed)
    started = time.monotonic()
    parent_sha = sha256_file(args.parent)
    model = PPO.load(args.parent, device="cpu")
    continuous = getattr(model, "continuous_final_bearing", False)
    demonstration, demo_report = load_replay(args.reference, "reference", parent_sha, continuous)
    retention, retention_report = load_replay(args.retention, "retention", parent_sha, continuous)
    paired = paired_report = None
    if args.pair_contrast is not None:
        paired, paired_report = load_paired_training(args.pair_contrast, parent_sha, continuous)
        paired_generator = torch.Generator().manual_seed(args.seed + 42)
    base_retention_size = len(retention["state"])
    extra_retention_size = 0
    extra_tasks = None
    extra_retention_report = None
    if args.extra_retention is not None:
        if args.extra_retention_tasks is not None:
            extra_tasks = json.loads(args.extra_retention_tasks.read_text(encoding="utf-8"))
            if not isinstance(extra_tasks, list) or not extra_tasks or not all(isinstance(task, str) for task in extra_tasks):
                raise ValueError("Extra replay requires a nonempty list of training task IDs")
        more, extra_retention_report = load_replay(args.extra_retention, "retention", parent_sha, continuous,
                                                   task_ids=extra_tasks)
        extra_retention_size = len(more["state"])
        retention = {key: torch.cat((column, more[key])) for key, column in retention.items()}
    recovery_report = None
    if args.recovery_reference is not None:
        recovery, recovery_report = load_replay(args.recovery_reference, "reference", parent_sha, continuous)
        demonstration = {key: torch.cat((column, recovery[key])) for key, column in demonstration.items()}
    if args.initialize is not None:
        initialized = PPO.load(args.initialize, device="cpu")
        if (getattr(initialized, "continuous_final_bearing", False) != continuous
                or not same_sensor_weights(model.policy.features_extractor, initialized.policy.features_extractor)):
            raise ValueError("Initialization checkpoint must share the cached encoder weights")
        model = initialized
    model.continuous_final_bearing = continuous
    if args.actor_width:
        state = torch.cat((demonstration["state"][:64], retention["state"][:64]))
        features = torch.cat((demonstration["features"][:64], retention["features"][:64]))
        with torch.no_grad():
            before = fit_action_mean(model.policy, features, state)
            widen_actor(model, args.actor_width, seed=args.seed)
            torch.testing.assert_close(fit_action_mean(model.policy, features, state), before)
    model.policy.set_training_mode(False)
    if args.anchor_to_initialization:
        count = base_retention_size if args.anchor_base_only else len(retention["state"])
        anchor_replay_actions(model.policy, retention, count)
    encoder = model.policy.features_extractor
    modules = (encoder.state_encoder, encoder.output, model.policy.mlp_extractor.policy_net, model.policy.action_net)
    parameters = [p for module in modules for p in module.parameters()]
    model.policy.optimizer.state.clear()
    initial = fit_metrics(model.policy, demonstration, retention)

    near = goal_distance_m(demonstration["state"]) < .055
    dwell = demonstration["dwell"].bool()
    pools = [mask.nonzero().flatten() for mask in (dwell, near & ~dwell, ~near)]
    relabel_pool = (goal_distance_m(demonstration["state"]) <= .18).nonzero().flatten()
    if any(len(pool) < 1 for pool in pools):
        raise ValueError("Demonstrations must cover approach, alignment and a successful dwell")
    for replay in (demonstration, retention):
        replay["state"][:, 0].mul_(STATE_DISTANCE_SCALE)
    position_weights = encoder.state_encoder[0].weight
    with torch.no_grad():
        position_weights[:, 0].div_(STATE_DISTANCE_SCALE)
    if paired is not None:
        paired["state"][:, 0].mul_(STATE_DISTANCE_SCALE)
        initial.update(paired_training_metrics(model.policy, paired))
    balance = torch.repeat_interleave(torch.tensor((24., 4., 1.)), torch.tensor((48, 64, 80)))
    optimizer = torch.optim.AdamW(parameters, lr=args.learning_rate, weight_decay=.0001)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.updates, eta_min=args.learning_rate * (.075 / .55))
    checkpoints = []
    for step in range(1, args.updates + 1):
        teacher = torch.cat([draw(generator, pool, count) for pool, count in zip(pools, (48, 64, 80))])
        anchor = draw_retention(generator, base_retention_size, len(retention["state"]), 192,
                                args.extra_retention_batch)
        feature_parts = [demonstration["features"][teacher], retention["features"][anchor]]
        state_parts = [demonstration["state"][teacher], retention["state"][anchor]]
        if args.goal_relabel_weight:
            extra = draw(generator, relabel_pool, 128)
            relabeled, targets = relabel_near_goal(
                demonstration["state"][extra], generator, continuous=continuous, minimum_turn=args.minimum_turn,
                alignment_distance_m=args.relabel_align_m,
            )
            relabeled[:, 0].mul_(STATE_DISTANCE_SCALE)
            feature_parts.append(demonstration["features"][extra])
            state_parts.append(relabeled)
        features = torch.cat(feature_parts)
        state = torch.cat(state_parts)
        mean = fit_action_mean(model.policy, features, state)
        imitation, replay, *alternate = mean.split([len(part) for part in state_parts])
        stop_loss = (balance * wheel_error(imitation - demonstration["action"][teacher])).mean()
        keep_loss = wheel_error(replay - retention["action"][anchor]).mean()
        loss = stop_loss + args.retention_weight * keep_loss
        if alternate:
            loss = loss + args.goal_relabel_weight * wheel_error(alternate[0] - targets, turn_weight=5.).mean()
        if paired is not None:
            selected = torch.randint(len(paired["state"]), (48,), generator=paired_generator)
            predicted = predict_paired_actions(model.policy, paired, selected)
            loss = loss + args.pair_contrast_weight * paired_turn_loss(predicted, paired["action"][selected])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(parameters, max_norm=2.)
        optimizer.step()
        scheduler.step()
        if step % args.save_every == 0 or step == args.updates:
            path = args.out / f"update-{step}.zip"
            save_candidate(model, path, position_weights, features[:8], state[:8])
            metrics = fit_metrics(model.policy, demonstration, retention)
            if paired is not None:
                metrics.update(paired_training_metrics(model.policy, paired))
            checkpoints.append({"updates": step, "file": path.name, "sha256": sha256_file(path), **metrics})
            print("STOP_IMITATION_WEIGHTS", json.dumps(checkpoints[-1]), flush=True)
    final = args.out / checkpoints[-1]["file"]
    restored = PPO.load(final, device="cpu")
    if getattr(restored, "continuous_final_bearing", False) != continuous:
        raise RuntimeError("The saved model changed the target encoding")
    write_json_atomic(args.out / "result.json", {
        "parent_sha256": parent_sha, "continuous_final_bearing": continuous,
        "demonstration_sha256": demo_report["replay_sha256"], "retention_sha256": retention_report["replay_sha256"],
        "demonstration_cases": demo_report["successful_cases"], "demonstration_samples": demo_report["samples"],
        "retention_cases": retention_report["cases"], "retention_samples": retention_report["samples"],
        "extra_retention_samples": extra_retention_size,
        "extra_retention_sha256": None if extra_retention_report is None else extra_retention_report["replay_sha256"],
        "extra_retention_tasks": extra_tasks,
        "extra_retention_batch": args.extra_retention_batch,
        "anchor_to_initialization": args.anchor_to_initialization,
        "anchor_base_only": args.anchor_base_only,
        "retention_weight": args.retention_weight, "goal_relabel_weight": args.goal_relabel_weight,
        "relabel_alignment_m": args.relabel_align_m,
        "actor_hidden_layers": [m.out_features for m in model.policy.mlp_extractor.policy_net if isinstance(m, nn.Linear)],
        "actor_parameters": sum(p.numel() for p in model.policy.mlp_extractor.policy_net.parameters())
                            + sum(p.numel() for p in model.policy.action_net.parameters()),
        "minimum_turn_rad_s": args.minimum_turn, "learning_rate": args.learning_rate,
        "initialization_sha256": parent_sha if args.initialize is None else sha256_file(args.initialize),
        "paired_training_samples": 0 if paired_report is None else paired_report["paired_training_samples"],
        "paired_training_sha256": None if paired_report is None else paired_report["paired_training_sha256"],
        "pair_contrast_weight": args.pair_contrast_weight,
        "recovery_samples": 0 if recovery_report is None else recovery_report["samples"],
        "recovery_replay_sha256": None if recovery_report is None else recovery_report["replay_sha256"],
        "seed": args.seed, "optimizer_updates": args.updates,
        "initial": initial, "checkpoints": checkpoints, "elapsed_wall_s": time.monotonic() - started,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--retention", type=Path, required=True)
    parser.add_argument("--extra-retention", type=Path)
    parser.add_argument("--extra-retention-tasks", type=Path)
    parser.add_argument("--extra-retention-batch", type=int, default=0)
    parser.add_argument("--pair-contrast", type=Path)
    parser.add_argument("--pair-contrast-weight", type=float, default=0.)
    parser.add_argument("--recovery-reference", type=Path)
    parser.add_argument("--initialize", type=Path)
    parser.add_argument("--anchor-to-initialization", action="store_true")
    parser.add_argument("--anchor-base-only", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--retention-weight", type=float, required=True)
    parser.add_argument("--goal-relabel-weight", type=float, default=0.)
    parser.add_argument("--relabel-align-m", type=float, default=REFERENCE_ALIGNMENT_M)
    parser.add_argument("--minimum-turn", type=float, default=0.)
    parser.add_argument("--learning-rate", type=float, default=.00055)
    parser.add_argument("--updates", type=int, default=7500)
    parser.add_argument("--save-every", type=int, default=2500)
    parser.add_argument("--seed", type=int, default=410)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--actor-width", type=int, default=0)
    args = parser.parse_args()
    if not np.isfinite(args.pair_contrast_weight) or args.pair_contrast_weight < 0 or (
            bool(args.pair_contrast) != (args.pair_contrast_weight > 0)):
        parser.error("Matched training requires both a replay directory and a positive turn contrast weight")
    weights = (args.retention_weight, args.goal_relabel_weight)
    if (min(args.updates, args.save_every, args.threads) < 1 or any(not np.isfinite(w) or w < 0 for w in weights)
            or not 0. <= args.minimum_turn <= .6 or not np.isfinite(args.learning_rate) or args.learning_rate <= 0.):
        parser.error("Expected positive update and thread counts and a finite nonnegative replay weight")
    if not 0. < args.relabel_align_m <= SuccessConfig().position_m:
        parser.error("The synthetic alignment distance must be within the position tolerance")
    if args.anchor_to_initialization and args.initialize is None:
        parser.error("Anchoring to initialization requires an explicit initialization checkpoint")
    if args.anchor_base_only and (not args.anchor_to_initialization or args.extra_retention is None):
        parser.error("Base-only anchoring requires an initialization and a separate replay dataset")
    if not 0 <= args.extra_retention_batch <= 192:
        parser.error("Extra replay count must be between 0 and 192 samples per batch")
    if (args.extra_retention_tasks is not None or args.extra_retention_batch) and args.extra_retention is None:
        parser.error("Extra replay selection requires an extra replay directory")
    if args.actor_width < 0:
        parser.error("Actor width must be positive or zero to retain the checkpoint width")
    args.out.mkdir(parents=True, exist_ok=False)
    train(args)


if __name__ == "__main__":
    main()
