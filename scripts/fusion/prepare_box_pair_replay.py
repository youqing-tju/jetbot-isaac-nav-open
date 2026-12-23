"""Balance the number of physically verified samples from each maneuver and route."""

from __future__ import annotations

import argparse
from pathlib import Path
import json

import numpy as np

from office_nav.fusion.box_pairs import pick_replay_arms
from office_nav.fusion.release import sha256_file, write_json_atomic


PHASE_SAMPLES = {"turn": 12, "pass": 14, "return": 10}


def prepare(captures, out, per_layout):
    records, reports, output_chunks = [], [], []
    for capture in captures:
        report = json.loads((capture / "result.json").read_text(encoding="utf-8"))
        replay = capture / "replay.npz"
        if (not report["paired_box"] or report["split"] != "train" or report["kind"] != "retention"
                or report["replay_sha256"] != sha256_file(replay)):
            raise ValueError(f"Invalid matched capture provenance for {capture}")
        with np.load(replay, allow_pickle=False) as saved:
            output_chunks.append({key: saved[key] for key in saved.files})
        records.extend(report["episodes"])
        reports.append(report)
    encoders = {(report["parent_sha256"], report["continuous_final_bearing"]) for report in reports}
    if len(encoders) != 1 or len({row["task_id"] for row in records}) != len(records):
        raise ValueError("Captures must share feature encoders and contain distinct tasks")
    parent, bearing = encoders.pop()
    fields = {key: np.concatenate([chunk[key] for chunk in output_chunks]) for key in output_chunks[0]}
    by_tick = {(task, tick): index for index, (task, tick) in enumerate(zip(fields["task_id"], fields["tick"], strict=True))}
    if len(by_tick) != len(fields["tick"]):
        raise ValueError("Duplicate task/tick in the demonstration arrays")
    arms = pick_replay_arms(records, per_layout=per_layout, phase_counts=PHASE_SAMPLES)

    out.mkdir(parents=True, exist_ok=True)
    summaries = {}
    for arm, rows in arms.items():
        directory = out / arm
        directory.mkdir(exist_ok=False)
        chosen = []
        for row in rows:
            for phase, size in PHASE_SAMPLES.items():
                ticks = row["phase_ticks"][phase]
                positions = np.linspace(0, len(ticks) - 1, size).round().astype(int)
                chosen.extend(by_tick[row["task_id"], ticks[position]] for position in positions)
        replay = directory / "replay.npz"
        np.savez_compressed(replay, **{key: array[chosen] for key, array in fields.items()})
        summary = {
            "kind": "retention", "split": "train", "parent_sha256": parent, "continuous_final_bearing": bearing,
            "replay_sha256": sha256_file(replay), "dwell_samples": 0, "samples": len(chosen),
            "cases": len(rows), "demonstrated_cases": len(rows), "successful_cases": sum(row["success"] for row in rows),
            "capture_replay_sha256": [report["replay_sha256"] for report in reports],
            "capture_bank_sha256": [report["bank_sha256"] for report in reports],
            "samples_per_task_phase": PHASE_SAMPLES, "tasks": [row["task_id"] for row in rows],
        }
        write_json_atomic(directory / "result.json", summary)
        summaries[arm] = summary
    write_json_atomic(out / "arm-selection.json", summaries)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, action="append", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pairs-per-layout", type=int, default=12)
    args = parser.parse_args()
    prepare(args.capture, args.out, args.pairs_per_layout)


if __name__ == "__main__":
    main()
