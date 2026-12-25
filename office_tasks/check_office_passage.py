"""Two reproducible Office passage tests with a scripted yielding driver."""
import csv
import math
from pathlib import Path

from .check_office_cart import OfficeCartEnv, DT


class Passage(OfficeCartEnv):
    def _fixed(self):
        return self.base_map, [], self.start, self.local_goal


def run(task, rows):
    env = Passage()
    try:
        c = env.cart
        cx, cy = c["block_x"], c["lane_y"]
        enter = (c["start_x"] - cx) / c["speed_mps"]
        leave = (cx - c["exit_x"]) / c["speed_mps"]
        cycle = enter + c["stop_s"] + leave + c["idle_s"]
        seconds = enter + (c["stop_s"] + 0.05 if task == "T1" else 0.05)
        env.phase = seconds / cycle
        env.start = (cx, cy - 0.70, math.pi / 2)
        env.local_goal = (cx, cy + 0.75)
        _, info = env.reset(seed=1)
        waiting = 0
        restarted = False
        assert info["cart_state"] == ("exit" if task == "T1" else "stop")
        for step in range(1, 401):
            state, x = env.cart_state()
            blocked = x is not None and abs(x - cx) < c["size_xyz"][0]/2 + 0.22
            yield_now = info["pose_map"][1] < cy and blocked
            velocity = 0.0 if yield_now else 0.12
            if yield_now:
                waiting += 1
            elif waiting:
                restarted = True
            _, _, done, timeout, info = env.step((velocity, 0.0))
            state, x = env.cart_state()
            rows.writerow([task, step, round(step*DT, 3), *info["pose_map"][:2], state,
                           x, velocity, info["collision"], info["success"]])
            if done or timeout:
                break
        passed = waiting > 0 and restarted and info["success"] and not info["collision"]
        print(task, "PASS" if passed else "FAIL", f"waited {waiting*DT:.1f} s",
              "arrived", info["success"], "collision", info["collision"])
        return passed
    finally:
        env.close()


if __name__ == "__main__":
    log = Path(__file__).resolve().with_name("passage_checks.csv")
    with log.open("w", newline="") as stream:
        rows = csv.writer(stream)
        rows.writerow(["task","step","sim_seconds","robot_x","robot_y","cart_state",
                       "cart_x","command_v","collision","success"])
        results = [run(task, rows) for task in ("T1","T2")]
    print("Trajectory file", log)
    print("PASSAGE_CHECK_PASS" if all(results) else "PASSAGE_CHECK_FAIL")
