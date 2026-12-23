"""Compare verified Lab throughput probes using measured GPU telemetry."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import median


def summarize_profiles(root):
    root = Path(root)
    cases = []
    for telemetry in root.glob("slots-*.gpu.csv"):
        name = telemetry.name.removesuffix(".gpu.csv")
        slots = int(name.split("-")[-1])
        directory = root / name
        with telemetry.open(newline="", encoding="utf-8") as stream:
            samples = [row for row in csv.reader(stream) if len(row) == 2]
        memory = [int(row[0].strip()) for row in samples if row[0].strip().isdigit()]
        utilization = [int(row[1].strip()) for row in samples if row[1].strip().isdigit()]
        case = {
            "envs": slots, "status": "incomplete",
            "peak_gpu_memory_mib": max(memory, default=None),
            "median_gpu_utilization_percent": median(utilization) if utilization else None,
        }
        result_path, checkpoint = directory / "result.json", directory / "final.zip"
        if result_path.is_file() and checkpoint.is_file() and checkpoint.stat().st_size > 0:
            run = json.loads(result_path.read_text(encoding="utf-8"))
            speed = run["environment_steps_per_s"]
            if slots != run["num_envs"] or run["execution"] != "train" or not math.isfinite(speed) or speed <= 0:
                raise ValueError(f"Malformed benchmark {name}")
            case.update(status="complete", environment_steps=run["steps"], environment_steps_per_s=speed)
        cases.append(case)
    cases.sort(key=lambda case: case["envs"])
    complete = [case for case in cases if case["status"] == "complete"]
    if not complete:
        raise ValueError("No complete Lab benchmark")
    winner = max(complete, key=lambda case: (case["environment_steps_per_s"], -case["envs"]))
    return {"selected_envs": winner["envs"], "cases": cases}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profiles", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    report = json.dumps(summarize_profiles(args.profiles), indent=2) + "\n"
    if args.out is not None:
        args.out.write_text(report, encoding="utf-8")
    print(report, end="")


if __name__ == "__main__":
    main()
