"""Fit and calibrate a sparse cart-yield correction from measured Office trajectories."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO
from torch.nn.functional import softplus

from isaaclab_ext.fit_stop_imitation import load_replay, wheel_error
from office_nav.fusion.cart_yield_policy import add_cart_correction, cart_motion_features, cart_range_features
from office_nav.fusion.cart_yield_synthetic import make_cart_motion_examples
from office_nav.fusion.release import sha256_file, write_json_atomic
from office_nav.fusion.stop_imitation import same_sensor_weights


def inputs(replay):
    return torch.cat((replay["features"], replay["state"]), dim=1)


def office_labels(folder, manifest):
    with np.load(folder / "replay.npz", allow_pickle=False) as saved:
        tasks = {task["id"]: task for task in manifest["tasks"]}
        enter = np.asarray([tasks[task]["cart"]["enter_s"] for task in saved["task_id"]])
        return torch.from_numpy(saved["yielding"] & (saved["tick"] * .10 >= enter + .10))




def static_range_examples(size, rng, features_for):
    """Generate clear and static-wall inputs without using held-out maps."""
    def random():
        return torch.rand((size, 1, 1), generator=rng)

    scan_bearings = torch.arange(360).view(1, 1, -1) * (torch.pi / 180) - torch.pi
    body_yaw = (random() - .5) * .9
    angles = scan_bearings + body_yaw
    sine, cosine = angles.sin(), angles.cos()
    left, right = .17 + .78 * random(), .17 + .78 * random()
    side = torch.where(sine >= 0, left, right) / sine.abs().clamp_min(1e-5)
    speed = random() * .23
    front = .45 + 2.8 * random() + torch.arange(3, -1, -1).view(1, -1, 1) * (.10 * speed)
    forward_range = torch.where(cosine > 0, front / cosine.clamp_min(1e-5), 12.)
    lidar = torch.minimum(side, forward_range).clamp(0., 12.) / 12.
    state = torch.zeros(len(lidar), 10)
    state[:, 1] = -body_yaw.flatten().sin()
    state[:, 2] = body_yaw.flatten().cos()
    state[:, 5:9] = speed.view(-1, 1) / .268
    return features_for(lidar, state)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--cache-encoder", type=Path, required=True)
    parser.add_argument("--retention", type=Path, required=True)
    parser.add_argument("--teacher", nargs=2, metavar=("REPLAY", "BANK"), type=Path, action="append", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--updates", type=int, default=700)
    parser.add_argument("--seed", type=int, default=7118)
    parser.add_argument("--raw-range", action="store_true")
    parser.add_argument("--motion-grid", action="store_true")
    parser.add_argument("--synthetic-motion", type=int, default=0)
    parser.add_argument("--lab-range", type=Path)
    parser.add_argument("--initialize-yield", type=Path)
    parser.add_argument("--learning-rate", type=float, default=6e-4)
    args = parser.parse_args()
    if args.synthetic_motion < 0 or ((args.synthetic_motion or args.lab_range or args.motion_grid) and not args.raw_range):
        parser.error("Synthetic cart motion requires raw range features")

    features_for = cart_motion_features if args.motion_grid else cart_range_features
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    rng = torch.Generator().manual_seed(args.seed)
    source = PPO.load(args.model, device="cpu")
    encoder = PPO.load(args.cache_encoder, device="cpu")
    cache_sha = sha256_file(args.cache_encoder)
    continuous = getattr(source, "continuous_final_bearing", False)
    if not same_sensor_weights(source.policy.features_extractor, encoder.policy.features_extractor):
        raise ValueError("Training replay changes the sensor contract")

    baseline, retention_report = load_replay(args.retention, "retention", cache_sha, continuous)
    lab = (static_range_examples(4800, rng, features_for) if args.raw_range
           else inputs(baseline)[baseline["state"][:, -1] == 0])
    lab_range_sha = None
    if args.lab_range is not None:
        descriptor = json.loads((args.lab_range / "result.json").read_text(encoding="utf-8"))
        replay_path = args.lab_range / "range-observations.npz"
        lab_range_sha = sha256_file(replay_path)
        if descriptor["split"] != "train" or descriptor["replay_sha256"] != lab_range_sha:
            raise ValueError("The raw Lab anchors must come from a verified training split")
        with np.load(replay_path, allow_pickle=False) as recorded:
            lab = features_for(
                torch.from_numpy(recorded["lidar_history"]), torch.from_numpy(recorded["state"]),
            )
    positive, negative, expected, source_hashes = [], [], [], []
    for replay_path, bank_path in args.teacher:
        data, report = load_replay(replay_path, "retention", cache_sha, continuous)
        if report["bank_sha256"] != sha256_file(bank_path):
            raise ValueError("The Office training schedule does not match the collected replay")
        manifest = json.loads(bank_path.read_text(encoding="utf-8"))
        label = office_labels(replay_path, manifest)
        if args.raw_range:
            with np.load(replay_path / "replay.npz", allow_pickle=False) as saved:
                observation_lidar = torch.from_numpy(saved["lidar_history"])
            observations = features_for(observation_lidar, data["state"])
        else:
            observations = inputs(data)
        positive.append(observations[label])
        negative.append(observations[~label])
        expected.append(data["action"][label])
        source_hashes.append(report["replay_sha256"])
    pos, neg, action = torch.cat(positive), torch.cat(negative), torch.cat(expected)
    if min(len(pos), len(neg), len(lab)) < 40:
        raise ValueError("The sampled hazard and safe approach groups are too small")

    synthetic = make_cart_motion_examples(args.synthetic_motion, rng, features_for) if args.synthetic_motion else None
    result = add_cart_correction(source, range_only=args.raw_range, motion_grid=args.motion_grid)
    head = result.policy.mlp_extractor
    if args.initialize_yield is not None:
        initial = PPO.load(args.initialize_yield, device="cpu").policy.mlp_extractor
        head.correction.load_state_dict(initial.correction.state_dict())
    optimizer = torch.optim.AdamW(head.correction.parameters(), lr=args.learning_rate)
    for _ in range(args.updates):
        match = torch.randint(len(pos), (128,), generator=rng)
        near = torch.randint(len(neg), (128,), generator=rng)
        retain = torch.randint(len(lab), (256,), generator=rng)
        lg, output = head.corrections(pos[match])
        safe, _ = head.corrections(neg[near])
        retained, _ = head.corrections(lab[retain])
        classification = softplus(-lg).mean() + softplus(safe).mean() + softplus(retained).mean()
        imitation = wheel_error(output - action[match]).mean()
        if synthetic is not None:
            syn_pos, syn_neg, syn_target = synthetic
            chosen = torch.randint(len(syn_pos), (128,), generator=rng)
            safe_chosen = torch.randint(len(syn_neg), (128,), generator=rng)
            prediction, steering = head.corrections(syn_pos[chosen])
            outside, _ = head.corrections(syn_neg[safe_chosen])
            classification = classification + softplus(-prediction).mean() + softplus(outside).mean()
            imitation = imitation + wheel_error(steering - syn_target[chosen]).mean()
        optimizer.zero_grad(set_to_none=True)
        (classification + 4 * imitation).backward()
        optimizer.step()

    args.out.mkdir(parents=True, exist_ok=False)
    summaries = {}
    with torch.no_grad():
        lab_risk = head.corrections(lab)[0].flatten()
        safe_risk = head.corrections(neg)[0].flatten()
        active_risk = head.corrections(pos)[0].flatten()
        for name, percentile in (("guarded", .999), ("sensitive", .975)):
            cut = torch.maximum(lab_risk.quantile(percentile), safe_risk.quantile(.95))
            head.activation_logit.copy_(cut)
            checkpoint = args.out / f"yield-{name}.zip"
            result.save(checkpoint)
            summaries[name] = {
                "cut": cut.item(), "checkpoint_sha256": sha256_file(checkpoint),
                "positive_fraction": (active_risk > cut).float().mean().item(),
                "office_clear_fraction": (safe_risk > cut).float().mean().item(),
                "lab_replay_fraction": (lab_risk > cut).float().mean().item(),
            }
    write_json_atomic(args.out / "result.json", {
        "model_sha256": sha256_file(args.model), "retention_sha256": retention_report["replay_sha256"],
        "synthetic_roll_in_count": args.synthetic_motion, "uses_raw_range_features": args.raw_range,
        "uses_motion_grid": args.motion_grid,
        "lab_range_replay_sha256": lab_range_sha, "learning_rate": args.learning_rate,
        "initialized_yield_sha256": sha256_file(args.initialize_yield) if args.initialize_yield else None, "office_replay_sha256": source_hashes, "positive_frames": len(pos), "office_clear_frames": len(neg),
        "lab_anchor_frames": len(lab), "seed": args.seed, "updates": args.updates, "variants": summaries,
    })


if __name__ == "__main__":
    main()
