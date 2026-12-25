"""Office cart environment and deterministic integration check."""
import json
import math
from pathlib import Path

from .check_t0 import OfficeT0, REPO, HERE, START, GOAL
from rl2d.env import DT
from rl2d.factory2d import FactoryMap
from atomlib.constants import SCAN_MAX
from atomlib.mapio import GridMap


class OfficeCartEnv(OfficeT0):
    def __init__(self, phase=0.0, start=START):
        self.cart = json.loads((REPO / "scenes/c_office_config.json").read_text())["obstacle"]
        self.phase = phase
        self.start = start
        super().__init__(str(HERE / "office.yaml"), fixed_episode={}, dynamic_obstacle=False,
                         random_obstacles=False, scan_noise=0, max_steps=2400)

    def _fixed(self):
        return self.base_map, [], self.start, GOAL

    def cart_state(self):
        c = self.cart
        speed = c["speed_mps"]
        enter = (c["start_x"] - c["block_x"]) / speed
        leave = (c["block_x"] - c["exit_x"]) / speed
        cycle = enter + c["stop_s"] + leave + c["idle_s"]
        t = (self.steps * DT + self.phase * cycle) % cycle
        if t < enter:
            return "enter", c["start_x"] - speed*t
        t -= enter
        if t < c["stop_s"]:
            return "stop", c["block_x"]
        t -= c["stop_s"]
        if t < leave:
            return "exit", c["block_x"] - speed*t
        return "idle", None

    def _obs_map(self):
        if self._obs_map_step == self.steps:
            return self._obs_map_cache
        _, x = self.cart_state()
        grid = self.fmap.grid
        result = self.fmap
        if x is not None:
            y = self.cart["lane_y"]
            w, h = self.cart["size_xyz"][:2]
            left, bottom = grid.world_to_cell(x-w/2, y-h/2)
            right, top = grid.world_to_cell(x+w/2, y+h/2)
            occ = grid.occ.copy()
            occ[max(0,math.floor(bottom)):max(0,math.ceil(top)),
                max(0,math.floor(left)):max(0,math.ceil(right))] = True
            result = FactoryMap(GridMap(occ, grid.resolution, grid.origin))
        self._obs_map_step, self._obs_map_cache = self.steps, result
        return result

    def _info(self, success, collision):
        info = super()._info(success, collision)
        state, x = self.cart_state()
        info["cart_state"] = state
        if x is not None:
            info["dyn_box"] = (x, self.cart["lane_y"], *self.cart["size_xyz"][:2])
        return info


def main():
    env = OfficeCartEnv()
    try:
        env.reset(seed=1)
        seen = [env.cart_state()[0]]
        for _ in range(350):
            _, _, done, timeout, info = env.step((0,0))
            assert not (done or timeout), info
            if info["cart_state"] != seen[-1]:
                seen.append(info["cart_state"])
        assert seen[:5] == ["enter","stop","exit","idle","enter"], seen
        print("Cart completed one cycle: entered, stopped, exited, hidden, entered again")
        c = env.cart
        env.start = (c["block_x"], c["lane_y"]-0.60, math.pi/2)
        env.phase = 0.8
        obs, _ = env.reset(seed=1)
        assert env.cart_state()[0] == "idle"
        clear = float(obs[180])*SCAN_MAX
        env.phase = 0.20
        obs, _ = env.reset(seed=1)
        blocked = float(obs[180])*SCAN_MAX
        assert env.cart_state()[0] == "stop" and 0.30 < blocked < 0.50 and blocked < clear
        print(f"LiDAR directly ahead: cart hidden {clear:.2f} m, aisle blocked {blocked:.2f} m")
        for _ in range(40):
            _, _, done, _, info = env.step((0.12,0))
            if done:
                break
        assert info["collision"] and info["cart_state"] == "stop", info
        print("Drove toward cart and detected collision. CART_CHECK_PASS")
    finally:
        env.close()


if __name__ == "__main__":
    main()
