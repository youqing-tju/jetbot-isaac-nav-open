"""Isaac Lab 版 PPO 训练（SB3，产物与 jetbot_rl_controller 兼容）。

用法（云电脑）:
    /home/admin/isaacsim/python.sh isaaclab_ext/train_lab.py --num-envs 64 --timesteps 2000000
"""

import argparse
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))


def main():
    # Isaac Lab 官方启动模式：自定义参数与 AppLauncher 参数共用一个 parser
    from isaaclab.app import AppLauncher

    parser = argparse.ArgumentParser()
    parser.add_argument("--num-envs", type=int, default=64)
    parser.add_argument("--timesteps", type=int, default=2_000_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default=None)
    parser.add_argument("--device", default="cpu",
                        help="策略网络设备。SB3 官方建议 MLP 策略用 CPU（GPU 只对 CNN 有收益），"
                             "且把显卡留给仿真/光追")
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()

    app_launcher = AppLauncher(args)
    simulation_app = app_launcher.app

    # 先建合并房间网格（env 构造时内部的 sim.reset 会初始化 RayCaster，
    # 那时 /World/Rooms 必须已存在）
    import omni.usd

    from isaaclab_ext.make_room_mesh import build_room_prim

    build_room_prim(omni.usd.get_context().get_stage(), args.num_envs, 7.0)
    print("[train_lab] 房间网格就绪", flush=True)

    run_dir = Path(args.out) if args.out else (
        REPO_ROOT / "runs" / f"lab_ppo_room_{time.strftime('%Y%m%d_%H%M%S')}"
    )
    run_dir.mkdir(parents=True, exist_ok=True)

    from isaaclab_rl.sb3 import Sb3VecEnvWrapper

    from isaaclab_ext.jetbot_nav_env import JetBotNavEnv, JetBotNavEnvCfg

    cfg = JetBotNavEnvCfg()
    cfg.scene.num_envs = args.num_envs

    env = JetBotNavEnv(cfg=cfg, render_mode=None)
    print("[train_lab] 环境创建完成", flush=True)

    env = Sb3VecEnvWrapper(env)
    print("[train_lab] SB3 包装完成", flush=True)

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
    print("[train_lab] PPO 就绪，开始训练", flush=True)
    model.learn(
        total_timesteps=args.timesteps,
        callback=CheckpointCallback(save_freq=100_000, save_path=str(run_dir / "checkpoints"),
                                    name_prefix="ppo_lab"),
    )
    model.save(str(run_dir / "best_model.zip"))
    print(f"[train_lab] 完成，权重: {run_dir / 'best_model.zip'}")


if __name__ == "__main__":
    main()
