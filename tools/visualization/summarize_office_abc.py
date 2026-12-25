"""Summarize matched Office A/B/C and C-final result files."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from office_nav.evaluation.office_abc import summarize_abc


MODE_LABELS = {
    "A": "Nav2 Conventional navigation",
    "B": "Nav2 Conventional control with PPO local takeover",
    "C": "Route-guided PPO wheel control throughout",
    "C-final": "Direct final-goal PPO wheel control throughout",
}


def write_summary(results, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    summary = summarize_abc(results)
    (output / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8",
    )
    fields = [
        "mode", "label", "episodes", "strict_success", "nav2_success",
        "collision", "timeout", "mean_simulation_s", "mean_path_length_m",
    ]
    with (output / "summary.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for mode, row in summary["modes"].items():
            writer.writerow({
                "mode": mode,
                "label": MODE_LABELS.get(mode, mode),
                **row,
            })
    lines = [
        "# Office A/B/C comparison results",
        "",
        "Strict success uses the shared contract: 3 cm, 2°, 0.01 m/s, 0.02 rad/s and 0.5 s hold. Nav2 action success is recorded separately.",
        "",
        "| Mode | Description | Strict success | Nav2 success | Collision | Timeout | Mean sim duration |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for mode, row in summary["modes"].items():
        lines.append(
            f"| {mode} | {MODE_LABELS.get(mode, mode)} | {row['strict_success']}/{row['episodes']} "
            f"| {row['nav2_success']}/{row['episodes']} | {row['collision']} | {row['timeout']} "
            f"| {row['mean_simulation_s']:.1f} s |"
        )
    (output / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result", action="append", required=True, metavar="MODE=PATH")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    results = {}
    for item in args.result:
        mode, path = item.split("=", 1)
        if mode in results:
            parser.error(f"Duplicate mode {mode}")
        results[mode] = json.loads(Path(path).read_text(encoding="utf-8"))
    print(json.dumps(write_summary(results, args.out), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
