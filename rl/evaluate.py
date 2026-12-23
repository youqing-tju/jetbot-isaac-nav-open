"""策略评测：加载训练好的模型，在仿真里跑 N 局，输出指标 JSON。

用法:
    /home/admin/isaacsim/python.sh rl/evaluate.py --model runs/.../best_model.zip --scene factory --episodes 50
    # 可视化观看策略表现（云桌面 GUI）:
    DISPLAY=:1 /home/admin/isaacsim/python.sh rl/evaluate.py --model ... --render
"""

import argparse
import json
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--scene", default="room", choices=["room", "factory"])
    p.add_argument("--episodes", type=int, default=50)
    p.add_argument("--algo", default="ppo", choices=["ppo", "sac"])
    p.add_argument("--render", action="store_true", help="开 GUI 窗口实时观看策略")
    args = p.parse_args()

    from isaacsim import SimulationApp

    simulation_app = SimulationApp({"headless": not args.render})

    from isaacsim.core.api import World
    from stable_baselines3 import PPO, SAC

    from rl.env import JetBotNavEnv
    from rl.metrics import EpisodeResult, aggregate

    world = World(stage_units_in_meters=1.0)
    # 保留域随机化以测泛化，但用固定种子序列保证可复现。
    env = JetBotNavEnv(world, scene_name=args.scene, render=args.render)
    model = (PPO if args.algo == "ppo" else SAC).load(args.model)

    episodes = []
    for ep in range(args.episodes):
        obs, _ = env.reset(seed=10_000 + ep)
        done = False
        info = {}
        step_dt = env.control_decimation * world.get_physics_dt()
        while not done:
            t0 = time.perf_counter()
            action, _ = model.predict(obs, deterministic=True)
            obs, _, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            if args.render:
                # 渲染模式下放慢到实时，才能看清
                time.sleep(max(0.0, step_dt - (time.perf_counter() - t0)))
        stats = info.get("episode_stats") or {}
        episodes.append(EpisodeResult(**stats))
        print(f"[eval] episode {ep + 1}/{args.episodes}: success={stats.get('success')}")

    result = aggregate(episodes)
    out = Path(args.model).parent / f"eval_{args.scene}_{args.episodes}.json"
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False))
    print(json.dumps(result, indent=2, ensure_ascii=False))
    print(f"[eval] 已写入 {out}")

    simulation_app.close()


if __name__ == "__main__":
    main()
