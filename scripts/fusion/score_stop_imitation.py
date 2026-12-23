"""Score fixed stop, cart, and box development suites for imitation checkpoints."""

from collections import Counter
import hashlib
import json
import math
from pathlib import Path
from statistics import median
import sys


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def score(suite, rows, tasks):
    result = {
        "cases": len(rows),
        "success": sum(row["success"] for row in rows),
        "collision": sum(row["collision"] for row in rows),
        "timeout": sum(row["timeout"] for row in rows),
    }
    if suite == "stop":
        result["ever_at_pose"] = sum("first_pose_s" in row["development"] for row in rows)
        result["max_hold_s"] = max(row["development"]["peak_hold_s"] for row in rows)
        result["median_last_linear_mps"] = median(row["actual_linear_mps"] for row in rows)
        result["median_last_yaw_error_deg"] = median(math.degrees(abs(row["heading_error_rad"])) for row in rows)
        times = [max(0.0, row["steps"] * .1 - row["development"]["first_pose_s"]) for row in rows if row["success"]]
        result["median_s_from_pose_to_success"] = median(times) if times else None
        result["passes"] = result["success"] >= 22 and not result["collision"] and median(times) <= 1.5
        result["successful_by_band"] = dict(Counter(tasks[row["task_id"]]["recovery_band"]
                                                     for row in rows if row["success"]))
    elif suite == "wait":
        for mode in ("wait", "clear"):
            subset = [r for r in rows if tasks[r["task_id"]]["recovery_wait"] == mode]
            timed = []
            for row in subset:
                cross = row["development"].get("cart_pass_s")
                clear = tasks[row["task_id"]]["cart"]["clear_s"]
                if cross is not None and clear <= cross <= (clear + 6. if mode == "wait" else 14.):
                    timed.append(row)
            result[mode] = {
                "cases": len(subset), "crossed_in_window": len(timed),
                "safe_crossed_in_window": sum(not row["collision"] for row in timed),
                "collision": sum(row["collision"] for row in subset),
                "collision_before_clear": sum(
                    row["collision"] and row["steps"] * .1 < tasks[row["task_id"]]["cart"]["clear_s"] for row in subset
                ),
            }
        result["passes"] = result["collision"] <= 1 and all(
            result[group]["safe_crossed_in_window"] >= 10 for group in ("wait", "clear")
        )
    elif suite == "box":
        result["safe_arrival_within_30cm"] = sum(
            not row["collision"] and row["development"].get("min_goal_distance_m", float("inf")) <= .30 for row in rows
        )
    return result


def main(root):
    reports = {}
    for path in sorted(root.glob("eval/*/*/result.json")):
        suite = path.parent.name
        label = path.parent.parent.name
        bank = root / "banks" / f"{suite}-val.json"
        tasks = {task["id"]: task for task in read(bank)["tasks"]}
        report = read(path)
        rows = report["episodes"]
        if (report["bank_sha256"] != hashlib.sha256(bank.read_bytes()).hexdigest()
                or report["split"] != "validation"
                or Counter(row["task_id"] for row in rows) != Counter(tasks.keys())):
            raise ValueError(f"Unexpected validation manifest or case coverage for {label}/{suite}")
        if not report["checkpoint_sha256"]:
            raise ValueError(f"Missing validation checkpoint digest in {path}")
        reports.setdefault(label, {})[suite] = {
            "checkpoint_sha256": report["checkpoint_sha256"], **score(suite, rows, tasks),
        }
    print(json.dumps(reports, indent=2, allow_nan=False))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
