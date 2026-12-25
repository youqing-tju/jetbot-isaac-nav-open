"""PPO / SAC training entrypoint.

Usage (cloud computer, headless):
    /home/admin/isaacsim/python.sh rl/train.py --algo ppo --scene room --timesteps 2000000
    /home/admin/isaacsim/python.sh rl/train.py --algo sac --scene factory --timesteps 1000000

Outputs: runs/<algo>_<scene>_<timestamp>/{best_model.zip, checkpoints/, tensorboard/}
"""

import argparse
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--algo", default="ppo", choices=["ppo", "sac"])
    p.add_argument("--scene", default="room", choices=["room", "factory"])
    p.add_argument("--timesteps", type=int, default=2_000_000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n-envs", type=int, default=1,
                   help="Parallel simulation instances (one per process; recommend 4 on a cloud machine with 32 cores and 16 GB VRAM)")
    p.add_argument("--gpu-physics", action="store_true",
                   help="Run PhysX solver on GPU (PhysxScene enableGPUDynamics + GPU broadphase)")
    p.add_argument("--render-first", action="store_true",
                   help="Open rendering window for env 0 (visualize training, slight throughput reduction)")
    p.add_argument("--decimation", type=int, default=3,
                   help="Control decimation: physics steps per control step. 3=10Hz, 2=15Hz (+50% throughput)")
    p.add_argument("--max-steps", type=int, default=800,
                   help="Maximum control steps per episode. At decimation=2, 800 steps=53s, enough for diagonal crossing and turns")
    p.add_argument("--resume", default=None,
                   help="Checkpoint .zip path; resume training (reset_num_timesteps=False keeps counter)")
    p.add_argument("--out", default=None)
    return p.parse_args()


def _make_worker(rank: int, scene: str, seed: int, gpu_physics: bool, render: bool,
                 decimation: int = 3):
    """SubprocVecEnv worker: one independent headless Isaac Sim per subprocess.

    Must use spawn (fork fails when CUDA has been initialized by parent).
    """
    def _init():
        from isaacsim import SimulationApp

        sim_app = SimulationApp({"headless": not render})
        from isaacsim.core.api import World

        from rl.env import JetBotNavEnv

        world = World(stage_units_in_meters=1.0, physics_dt=1.0 / 30.0)
        env = JetBotNavEnv(world, scene_name=scene, control_decimation=decimation,
                           gpu_physics=gpu_physics, render=render)
        env.reset(seed=seed + rank * 1000)
        env._sim_app = sim_app  # Keep attached to env to avoid garbage collection
        return env
    return _init


def main():
    args = parse_args()
    run_dir = Path(args.out) if args.out else (
        REPO_ROOT / "runs" / f"{args.algo}_{args.scene}_{time.strftime('%Y%m%d_%H%M%S')}"
    )
    run_dir.mkdir(parents=True, exist_ok=True)

    from stable_baselines3 import PPO, SAC
    from stable_baselines3.common.callbacks import CheckpointCallback
    from stable_baselines3.common.monitor import Monitor
    from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor

    simulation_app = None
    if args.n_envs > 1:
        # Multiprocess parallelism: one Isaac Sim instance per child; parent runs only the policy network.
        env = VecMonitor(
            SubprocVecEnv(
                [_make_worker(i, args.scene, args.seed, args.gpu_physics,
                              args.render_first and i == 0, args.decimation)
                 for i in range(args.n_envs)],
                start_method="spawn",
            )
        )
    else:
        # Order-sensitive: SimulationApp must precede all omni/isaacsim imports.
        from isaacsim import SimulationApp

        # --render-first opens GUI in single env (requires DISPLAY), visualizing training.
        simulation_app = SimulationApp({"headless": not args.render_first})

        from isaacsim.core.api import World

        from rl.env import JetBotNavEnv

        # Physics step 1/30 + adjustable decimation: 3=10Hz, 2=15Hz (+10% throughput).
        world = World(stage_units_in_meters=1.0, physics_dt=1.0 / 30.0)
        env = Monitor(
            JetBotNavEnv(world, scene_name=args.scene, control_decimation=args.decimation,
                         max_steps=args.max_steps,
                         gpu_physics=args.gpu_physics, render=args.render_first),
            filename=str(run_dir / "monitor"),
        )

    if args.resume:
        cls = PPO if args.algo == "ppo" else SAC
        model = cls.load(args.resume, env=env, tensorboard_log=str(run_dir / "tensorboard"))
        print(f"[train] Resuming checkpoint: {args.resume}")
    elif args.algo == "ppo":
        model = PPO(
            "MlpPolicy", env, seed=args.seed, verbose=1,
            learning_rate=3e-4, n_steps=2048, batch_size=256,
            gamma=0.99, gae_lambda=0.95, clip_range=0.2, ent_coef=0.005,
            policy_kwargs=dict(net_arch=[256, 256]),
            tensorboard_log=str(run_dir / "tensorboard"),
        )
    else:
        model = SAC(
            "MlpPolicy", env, seed=args.seed, verbose=1,
            learning_rate=3e-4, buffer_size=300_000, batch_size=256,
            gamma=0.99, tau=0.005,
            policy_kwargs=dict(net_arch=[256, 256]),
            tensorboard_log=str(run_dir / "tensorboard"),
        )

    callbacks = [
        CheckpointCallback(
            save_freq=50_000, save_path=str(run_dir / "checkpoints"), name_prefix=args.algo
        ),
    ]
    print(f"[train] {args.algo} on {args.scene}, Output directory: {run_dir}")
    model.learn(total_timesteps=args.timesteps, callback=callbacks,
                reset_num_timesteps=args.resume is None)
    model.save(str(run_dir / "best_model.zip"))
    print(f"[train] Completed, weights: {run_dir / 'best_model.zip'}")

    if simulation_app is not None:
        simulation_app.close()
    env.close()


if __name__ == "__main__":
    main()
