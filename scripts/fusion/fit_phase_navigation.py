"""Correct guided actions from cached training episodes while preserving final actions."""

import argparse
import json
from pathlib import Path

import torch
from stable_baselines3 import PPO

from isaaclab_ext.fit_stop_imitation import load_replay, wheel_error
from office_nav.fusion.phase_policy import GoalPhasePolicy
from office_nav.fusion.release import sha256_file, write_json_atomic
from office_nav.fusion.stop_imitation import same_sensor_weights


def guided_data(path, cache_sha, continuous):
    data, report = load_replay(path, "retention", cache_sha, continuous)
    guided = data["state"][:, -1] == 0
    if not guided.any():
        raise ValueError(f"No guided training steps in {path}")
    return {key: data[key][guided] for key in ("state", "features", "action")}, report["replay_sha256"]


def predict(policy, data, selected=slice(None)):
    features = policy.features_extractor.fuse_phases(data["features"][selected], data["state"][selected])
    return policy.mlp_extractor.forward_actor(features)


def train(args):
    torch.set_num_threads(args.threads)
    model = PPO.load(args.model, device="cpu")
    encoder = PPO.load(args.cache_encoder, device="cpu")
    policy = model.policy
    if not isinstance(policy, GoalPhasePolicy):
        raise ValueError("Expected a PPO with separate guided and final actions")
    if not same_sensor_weights(policy.features_extractor, encoder.policy.features_extractor):
        raise ValueError("Cached replay sensors differ from the optimization model")

    cache_sha = sha256_file(args.cache_encoder)
    continuous = getattr(model, "continuous_final_bearing", False)
    retention, retention_sha = guided_data(args.retention, cache_sha, continuous)
    teachers, teacher_hashes = zip(*(guided_data(path, cache_sha, continuous) for path in args.teacher), strict=True)
    with torch.no_grad():
        retention["action"] = predict(policy, retention)
    route_modules = (policy.features_extractor.state_encoder, policy.features_extractor.output,
                     policy.mlp_extractor.route.policy_net, policy.mlp_extractor.route_action)
    adjustable = [parameter for module in route_modules for parameter in module.parameters()]
    adjustable_ids = {id(parameter) for parameter in adjustable}
    frozen = [(parameter, parameter.detach().clone()) for parameter in policy.parameters()
              if id(parameter) not in adjustable_ids]
    for parameter, _ in frozen:
        parameter.requires_grad_(False)

    optimizer = torch.optim.Adam(adjustable, lr=args.learning_rate)
    anchor_rng = torch.Generator().manual_seed(args.seed)
    teacher_rng = torch.Generator().manual_seed(args.seed + 1)
    policy.optimizer.state.clear()
    args.out.mkdir(parents=True, exist_ok=False)
    report = {
        "source_model_sha256": sha256_file(args.model), "source_feature_weights_sha256": cache_sha,
        "retention_sha256": retention_sha, "teacher_sha256": list(teacher_hashes),
        "retention_guided_frames": len(retention["state"]),
        "teacher_guided_frames": [len(data["state"]) for data in teachers],
        "seed": args.seed, "updates": args.updates, "learning_rate": args.learning_rate,
        "retention_weight": args.retention_weight, "checkpoints": [],
    }

    for update in range(1, args.updates + 1):
        indices = torch.randint(len(retention["state"]), (256,), generator=anchor_rng)
        anchor_delta = predict(policy, retention, indices) - retention["action"][indices]
        anchor_loss = wheel_error(anchor_delta).mean()

        teacher_losses = []
        for data in teachers:
            selected = torch.randint(len(data["state"]), (96 // len(teachers),), generator=teacher_rng)
            delta = predict(policy, data, selected) - data["action"][selected]
            teacher_losses.append(wheel_error(delta).mean())
        teacher_loss = torch.stack(teacher_losses).mean()
        loss = teacher_loss + args.retention_weight * anchor_loss
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(adjustable, 1., error_if_nonfinite=True)
        optimizer.step()

        if update % args.save_every == 0 or update == args.updates:
            if any(not torch.equal(parameter, before) for parameter, before in frozen):
                raise RuntimeError("A frozen feature, value, or final-action weight changed")
            with torch.no_grad():
                anchor_rms = (predict(policy, retention).clamp(-1, 1)
                              - retention["action"].clamp(-1, 1)).square().mean().sqrt()
            checkpoint = args.out / f"guided-{update}.zip"
            model.save(checkpoint)
            report["checkpoints"].append({
                "update": update, "path": checkpoint.name, "sha256": sha256_file(checkpoint),
                "retention_action_rms": anchor_rms.item(), "teacher_batch_loss": teacher_loss.item(),
            })
            write_json_atomic(args.out / "result.json", report)

    print(json.dumps(report, allow_nan=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--cache-encoder", type=Path, required=True)
    parser.add_argument("--retention", type=Path, required=True)
    parser.add_argument("--teacher", type=Path, required=True, action="append")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=2026120601)
    parser.add_argument("--updates", type=int, default=800)
    parser.add_argument("--save-every", type=int, default=400)
    parser.add_argument("--learning-rate", type=float, default=1.e-4)
    parser.add_argument("--retention-weight", type=float, default=12.)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if min(args.updates, args.save_every, args.threads) <= 0 or len(args.teacher) > 96:
        parser.error("Use positive update, save, and thread counts and at most 96 teacher inputs")
    train(args)


if __name__ == "__main__":
    main()
