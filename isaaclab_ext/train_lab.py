"""PPO training in Isaac Lab (SB3; outputs compatible with jetbot_rl_controller).

Usage (cloud computer):
    /home/admin/isaacsim/python.sh isaaclab_ext/train_lab.py --num-envs 64 --timesteps 2000000
"""

import argparse
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))


def main():
    # Official Isaac Lab launch pattern: custom arguments share a parser with AppLauncher arguments.
    from isaaclab.app import AppLauncher

    parser = argparse.ArgumentParser()
    parser.add_argument("--num-envs", type=int, default=64)
    parser.add_argument("--timesteps", type=int, default=2_000_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default=None)
    parser.add_argument("--device", default="cpu",
                        help="Policy device. SB3 recommends CPU for MLP policies (GPU benefits CNNs), "
                             "leaving GPU resources for simulation and ray tracing")
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()

    app_launcher = AppLauncher(args)
    simulation_app = app_launcher.app

    # Build merged room mesh first (the env constructor's sim.reset initializes RayCaster,
    # which requires /World/Rooms to exist).
    import omni.usd

    from isaaclab_ext.make_room_mesh import build_room_prim

    build_room_prim(omni.usd.get_context().get_stage(), args.num_envs, 7.0)
    print("[train_lab] Room mesh ready", flush=True)

    run_dir = Path(args.out) if args.out else (
        REPO_ROOT / "runs" / f"lab_ppo_room_{time.strftime('%Y%m%d_%H%M%S')}"
    )
    run_dir.mkdir(parents=True, exist_ok=True)

    from isaaclab_rl.sb3 import Sb3VecEnvWrapper

    from isaaclab_ext.jetbot_nav_env import JetBotNavEnv, JetBotNavEnvCfg

    cfg = JetBotNavEnvCfg()
    cfg.scene.num_envs = args.num_envs

    env = JetBotNavEnv(cfg=cfg, render_mode=None)
    print("[train_lab] Environment created", flush=True)

    env = Sb3VecEnvWrapper(env)
    print("[train_lab] SB3 wrapper ready", flush=True)

    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import CheckpointCallback

    model = PPO(
        "MlpPolicy", env, seed=args.seed, verbose=1,
        device=args.device,
        learning_rate=3e-4, n_steps=2048, batch_size=8192,
        gamma=0.99, gae_lambda=0.95, clip_range=0.2, ent_coef=0.005,
        policy_kwargs=dict(net_arch=[256, 256]),
        tensorboard_log=str(run_dir / "tensorboard"),
    )
    print("[train_lab] PPO ready; starting training", flush=True)
    model.learn(
        total_timesteps=args.timesteps,
        callback=CheckpointCallback(save_freq=100_000, save_path=str(run_dir / "checkpoints"),
                                    name_prefix="ppo_lab"),
    )
    model.save(str(run_dir / "best_model.zip"))
    print(f"[train_lab] Training completed, weights: {run_dir / 'best_model.zip'}")


if __name__ == "__main__":
    main()
