"""Load one released policy and infer signed wheel speeds from a depth sample."""

import argparse
import json
from pathlib import Path

import numpy as np

from .depth_history import DepthHistory
from .policy_io import wheel_targets_from_action
from .preprocess import ObservationHistory, bin_lidar_xy, encode_state


def observation_from_sample(sample_dir):
    sample_dir = Path(sample_dir)
    depth = np.load(sample_dir / "depth.npy", allow_pickle=False)
    depth_history = DepthHistory(num_envs=1)
    depth_history.reset(depth)
    points = np.load(sample_dir / "lidar.npz")["points"][:, :2]
    scan = bin_lidar_xy(points)
    history = ObservationHistory(num_envs=1)
    history.reset(scan[None, :])
    state = encode_state(
        goal_xy=(1.0, 0.0),
        robot_xy=(0.0, 0.0),
        robot_yaw_rad=0.0,
        goal_yaw_rad=0.0,
        measured_wheel_rad_s=(0.0, 0.0),
        previous_action_rad_s=(0.0, 0.0),
    )
    return {
        "depth_history": depth_history.observation(),
        "lidar_history": history.normalized(),
        "state": state[None, ...],
    }


def predict_wheel_speeds(model_path, sample_dir, device="cpu"):
    from stable_baselines3 import PPO

    model = PPO.load(str(model_path), device=device)
    action, _ = model.predict(observation_from_sample(sample_dir), deterministic=True)
    return np.asarray(wheel_targets_from_action(action), dtype=np.float32)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--samples", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    wheels = predict_wheel_speeds(args.model, args.samples, args.device)
    print(
        json.dumps(
            {
                "model": str(args.model),
                "sample": str(args.samples),
                "wheel_rad_s": wheels.tolist(),
                "order": ["left", "right"],
                "note": "Inference only; this command does not drive a robot.",
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
