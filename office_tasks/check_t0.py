"""Office T0 smoke test for the shared JetBot repository."""
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
try:
    import numpy as np
    from rl2d.env import FactoryNavEnv
except ModuleNotFoundError as error:
    sys.exit(f"当前 Python 找不到 {error.name}。请用同学三运行二维训练的 Python 再试。")

START = (3.20, -14.30, math.radians(98.4))
GOAL = (1.60, -3.46)


class OfficeT0(FactoryNavEnv):
    def _fixed(self):
        # The Office map already uses Isaac world metres.
        return self.base_map, [], START, GOAL


def main():
    env = OfficeT0(str(HERE / "office.yaml"), mode="e2e", fixed_episode={},
                   random_obstacles=False, dynamic_obstacle=False, scan_noise=0)
    try:
        obs, start = env.reset(seed=1)
        assert start["pose_map"] == START and start["goal_map"] == GOAL
        assert all(env.base_map.is_free(*point, radius=0.12) for point in (START[:2], GOAL))
        assert obs.shape == (365,) and np.isfinite(obs).all()
        print("地图已加载，起点 (3.20, -14.30)，终点 (1.60, -3.46)")
        for _ in range(10):
            obs, _, done, timeout, info = env.step((0.10, 0.0))
            assert not (done or timeout or info["collision"]), info
        distance = math.dist(START[:2], info["pose_map"][:2])
        assert math.isclose(distance, 0.10, abs_tol=1e-5)
        print(f"前进 {distance:.2f} 米，未碰撞")
        _, reset_info = env.reset(seed=1)
        assert reset_info["pose_map"] == START and reset_info["steps"] == 0
        print("已回到起点。T0_CHECK_PASS")
    finally:
        env.close()


if __name__ == "__main__":
    main()
