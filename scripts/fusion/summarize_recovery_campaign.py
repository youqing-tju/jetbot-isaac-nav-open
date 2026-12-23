"""Validate and summarize completed recovery campaign cases."""

from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
from statistics import median
import sys


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as data:
        for block in iter(lambda: data.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def score(campaign, job):
    name, seed, steps, slots, terminal, mode = (job / "config.tsv").read_text().split()
    training = read(job / "train/result.json")
    evaluation = read(job / "validation/result.json")
    if name.startswith("stop-"):
        bank, dev_bank = "stop-train", "stop-val"
    else:
        bank, dev_bank = ("wait-05" if "wait-05" in name else "wait-25"), "wait-val"
    model_hash = digest(job / "train/final.zip")
    tasks = read(campaign / "banks" / f"{dev_bank}.json")["tasks"]
    by_id = {task["id"]: task for task in tasks}
    rows = evaluation["episodes"]
    if (
        training["checkpoint_sha256"] != model_hash
        or evaluation["checkpoint_sha256"] != model_hash
        or evaluation["bank_sha256"] != digest(campaign / "banks" / f"{dev_bank}.json")
        or training["bank_sha256"] != digest(campaign / "banks" / f"{bank}.json")
        or evaluation["split"] != "validation"
        or training["goal_mode"] != mode or evaluation["goal_mode"] != mode
        or training["num_envs"] != int(slots)
        or training["num_envs"] * training["steps_per_environment"] != 10752
        or training["terminal_speed_weight"] != float(terminal)
        or training.get("continuous_final_bearing", False) != (name == "stop-continuous")
        or evaluation.get("continuous_final_bearing", False) != (name == "stop-continuous")
        or training["steps"] != int(steps) or training["seed"] != int(seed)
        or Counter(row["task_id"] for row in rows) != Counter(by_id.keys())
    ):
        raise ValueError(f"Checkpoint or evaluation provenance differs for {job.name}")
    groups = defaultdict(Counter)
    goal_latencies = []
    for row in rows:
        task = by_id[row["task_id"]]
        group = task.get("recovery_band") or task["recovery_wait"]
        data = row.get("development", {})
        counts = groups[group]
        for key in ("success", "collision", "timeout"):
            counts[key] += row[key]
        if "recovery_band" in task:
            counts["ever_at_pose"] += "first_pose_s" in data
            if row["success"]:
                goal_latencies.append(max(0., row["steps"] * .1 - data["first_pose_s"]))
        else:
            crossed = data.get("cart_pass_s")
            counts["gate"] += crossed is not None
            deadline = task["cart"]["clear_s"] + 6. if group == "wait" else 14.
            counts["safe_gate_by_deadline"] += crossed is not None and crossed <= deadline and not row["collision"]
    return {
        "checkpoint_sha256": model_hash, "parent_sha256": training["parent_sha256"],
        "steps": training["steps"], "steps_per_environment": training["steps_per_environment"],
        "num_envs": training["num_envs"], "terminal_speed_weight": training["terminal_speed_weight"],
        "continuous_final_bearing": training.get("continuous_final_bearing", False),
        "episodes": len(rows), "groups": {name: dict(counts) for name, counts in groups.items()},
        "training_outcomes": training["outcomes"],
        "median_s_from_pose_to_success": median(goal_latencies) if goal_latencies else None,
        "steps_per_second": training["environment_steps_per_s"],
    }


def main():
    campaign = Path(sys.argv[1])
    jobs = sorted(job for job in (campaign / "runs").iterdir() if (job / "done").is_file())
    results = {job.name: score(campaign, job) for job in jobs}
    if not results:
        raise ValueError("No cases have completed both training and validation")
    print(json.dumps(results, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
