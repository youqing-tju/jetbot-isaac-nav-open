"""PPO / SAC 训练入口。

用法（云电脑，headless）:
    /home/admin/isaacsim/python.sh rl/train.py --algo ppo --scene room --timesteps 2000000
    /home/admin/isaacsim/python.sh rl/train.py --algo sac --scene factory --timesteps 1000000

产物: runs/<algo>_<scene>_<时间戳>/{best_model.zip, checkpoints/, tensorboard/}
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
                   help="并行仿真实例数（每个实例一个进程，云电脑 32 核 16GB 显存建议 4）")
    p.add_argument("--gpu-physics", action="store_true",
                   help="PhysX 求解上 GPU（PhysxScene enableGPUDynamics + GPU broadphase）")
    p.add_argument("--render-first", action="store_true",
                   help="0 号环境开渲染窗口（训练可视化，会拖慢整体一点）")
    p.add_argument("--decimation", type=int, default=3,
                   help="控制抽取：每个控制步的物理步数。3=10Hz 控制，2=15Hz（吞吐 +50%）")
    p.add_argument("--max-steps", type=int, default=800,
                   help="单局最长控制步数。decimation=2 时 800 步=53s，够斜穿房间+转弯余量")
    p.add_argument("--resume", default=None,
                   help="检查点 .zip 路径，断点续训（reset_num_timesteps=False 继续计数）")
    p.add_argument("--out", default=None)
    return p.parse_args()


def _make_worker(rank: int, scene: str, seed: int, gpu_physics: bool, render: bool,
                 decimation: int = 3):
    """SubprocVecEnv worker：每个子进程独立起一个 headless Isaac Sim。

    必须用 spawn（fork 会在父进程已初始化 CUDA 时炸掉）。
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
        env._sim_app = sim_app  # 挂在 env 上防止被 GC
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
        # 多进程并行：每个子进程一个 Isaac Sim 实例，父进程只跑策略网络
        env = VecMonitor(
            SubprocVecEnv(
                [_make_worker(i, args.scene, args.seed, args.gpu_physics,
                              args.render_first and i == 0, args.decimation)
                 for i in range(args.n_envs)],
                start_method="spawn",
            )
        )
    else:
        # 顺序敏感：SimulationApp 必须先于一切 omni/isaacsim import
        from isaacsim import SimulationApp

        # --render-first 在单环境下开 GUI 窗口（需 DISPLAY），训练过程可视化
        simulation_app = SimulationApp({"headless": not args.render_first})

        from isaacsim.core.api import World

        from rl.env import JetBotNavEnv

        # 物理步长 1/30 + 控制抽取可调：3=10Hz 控制，2=15Hz（吞吐 +10%）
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
        print(f"[train] 从检查点续训: {args.resume}")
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
    print(f"[train] {args.algo} on {args.scene}, 输出目录: {run_dir}")
    model.learn(total_timesteps=args.timesteps, callback=callbacks,
                reset_num_timesteps=args.resume is None)
    model.save(str(run_dir / "best_model.zip"))
    print(f"[train] 完成，权重: {run_dir / 'best_model.zip'}")

    if simulation_app is not None:
        simulation_app.close()
    env.close()


if __name__ == "__main__":
    main()
