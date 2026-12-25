"""Follow the Office reference route in the existing 2D environment."""
import csv
import json
import math
import sys
from pathlib import Path

folder = Path(__file__).resolve().parent
from .check_t0 import OfficeT0, START, GOAL, REPO

def main():
    config = json.loads((REPO / "scenes/c_office_config.json").read_text())
    route = config["route"]
    if tuple(route[0]) != START[:2] or tuple(route[-1]) != GOAL:
        sys.exit("Scene start/goal changed; verify configuration.")
    env = OfficeT0(str(folder / "office.yaml"), fixed_episode={}, random_obstacles=False,
                   dynamic_obstacle=False, scan_noise=0, max_steps=2400)
    log = folder / "t0_route.csv"
    with log.open("w", newline="") as stream:
        rows = csv.writer(stream)
        rows.writerow(["step", "x_m", "y_m", "yaw_rad", "waypoint", "collision", "success"])
        try:
            _, info = env.reset(seed=1)
            index = 1
            while True:
                x, y, yaw = info["pose_map"]
                if index < len(route)-1 and math.dist((x, y), route[index]) < 0.025:
                    index += 1
                gx, gy = route[index]
                error = math.atan2(gy-y, gx-x) - yaw
                error = math.atan2(math.sin(error), math.cos(error))
                action = (0.12 if abs(error) < 0.08 else 0.0, max(-0.8, min(0.8, 2*error)))
                _, _, done, timeout, info = env.step(action)
                rows.writerow([info["steps"], *info["pose_map"], index, info["collision"], info["success"]])
                if done or timeout:
                    print("T0_ROUTE_PASS" if info["success"] else "T0_ROUTE_FAIL",
                          "steps", info["steps"], "collision", info["collision"], "timeout", timeout)
                    print("Trajectory file", log)
                    break
        finally:
            env.close()

if __name__ == "__main__":
    main()
