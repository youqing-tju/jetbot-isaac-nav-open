"""Combine two compatible fusion checkpoints into a typed-goal PPO."""

import argparse
import hashlib
import json
from pathlib import Path

from stable_baselines3 import PPO

from office_nav.fusion.phase_policy import combine_goal_phases


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--route", type=Path, required=True)
    parser.add_argument("--final", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.suffix != ".zip" or args.out.exists() or args.out.with_suffix(".json").exists():
        parser.error("--out must name a new ZIP file and a new provenance file")
    route = PPO.load(args.route, device="cpu")
    final = PPO.load(args.final, device="cpu")
    model = combine_goal_phases(route, final)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    model.save(args.out)
    restored = PPO.load(args.out, device="cpu")
    if restored.policy_class != model.policy_class:
        raise RuntimeError("The standard PPO loader lost the goal-conditioned policy")
    report = {
        "route_sha256": sha(args.route),
        "final_sha256": sha(args.final),
        "checkpoint_sha256": sha(args.out),
        "continuous_final_bearing": model.continuous_final_bearing,
    }
    args.out.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
