"""Check model reload, manifest hash, and finite bounded wheel-speed inference."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from office_nav.fusion.infer_example import predict_wheel_speeds


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--mode", choices=("lidar", "depth"), required=True)
    parser.add_argument(
        "--samples", type=Path, default=Path("rgbd_stage/samples/reset_01")
    )
    args = parser.parse_args()
    manifest_path = args.model.parent / "model_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest["mode"] != args.mode:
        raise ValueError(f"Manifest mode mismatch: {manifest['mode']} != {args.mode}")
    digest = hashlib.sha256(args.model.read_bytes()).hexdigest()
    if digest != manifest["weight_sha256"]:
        raise ValueError("Model weight SHA-256 does not match its manifest")
    wheels = predict_wheel_speeds(args.model, args.samples)
    if wheels.shape != (2,) or not np.isfinite(wheels).all() or np.any(np.abs(wheels) > 8.0):
        raise ValueError(f"Invalid wheel speeds: {wheels}")
    report = {
        "status": "PASS",
        "model": str(args.model),
        "mode": args.mode,
        "weight_sha256": digest,
        "wheel_rad_s": wheels.tolist(),
        "short_training": manifest["short_training"],
        "formal_training_completed": manifest["formal_training_completed"],
    }
    if args.mode == "depth":
        import torch
        from stable_baselines3 import PPO

        from office_nav.fusion.infer_example import observation_from_sample

        model = PPO.load(str(args.model), device="cpu")
        observations = {
            key: torch.as_tensor(value, dtype=torch.float32)
            for key, value in observation_from_sample(args.samples).items()
        }
        model.policy.features_extractor(observations).sum().backward()
        gradients = {}
        for name in ("cnn", "gru"):
            encoder = getattr(model.policy.features_extractor.depth_temporal, name)
            gradients[name] = any(
                parameter.grad is not None
                and bool(torch.isfinite(parameter.grad).all())
                and bool(parameter.grad.abs().sum() > 0)
                for parameter in encoder.parameters()
            )
        if not all(gradients.values()):
            raise ValueError(f"Visual branch gradient check failed: {gradients}")
        report["depth_gradients_nonzero"] = gradients
    output = args.model.parent / "release_check.json"
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"MODEL_RELEASE_PASS {json.dumps(report)}")


if __name__ == "__main__":
    main()
