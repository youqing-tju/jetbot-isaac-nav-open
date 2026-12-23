"""Audit fixed evaluation coverage and freeze the selected checkpoint."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from office_nav.fusion.randomized_tasks import read_bank
from office_nav.fusion.release import sha256_file


OUTCOMES = ("success", "collision", "timeout")
RUNS = ("warm-guided", "warm-final", "scratch-guided")


def summarize_episodes(tasks, episodes):
    expected = {task["id"]: task["family"] for task in tasks}
    counts = Counter(episode["task_id"] for episode in episodes)
    if not expected or len(expected) != len(tasks) or counts != Counter(expected.keys()):
        raise ValueError("Expected exactly one recorded outcome for each frozen task")
    by_family = defaultdict(Counter)
    overall = Counter(dict.fromkeys(OUTCOMES, 0))
    for episode in episodes:
        outcomes = [key for key in OUTCOMES if episode[key]]
        if len(outcomes) != 1:
            raise ValueError(f"Ambiguous outcome for {episode['task_id']}")
        result, = outcomes
        family = expected[episode["task_id"]]
        if episode.get("family", family) != family:
            raise ValueError("Recorded task family disagrees with its frozen definition")
        by_family[family][result] += 1
        overall[result] += 1
    scores = {
        family: {"episodes": sum(rows.values()), **{key: rows[key] for key in OUTCOMES}}
        for family, rows in sorted(by_family.items())
    }
    macro = sum(row["success"] / row["episodes"] for row in scores.values()) / len(scores)
    return {"episodes": len(episodes), "macro_success": macro, "outcomes": dict(overall), "families": scores}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bank", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--checkpoints", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    validation = read_bank(args.bank, expected_split="validation")
    bank_hash = sha256_file(args.bank)
    scores = {}
    for run in RUNS:
        result = json.loads((args.validation / run / "result.json").read_text(encoding="utf-8"))
        if result["bank_sha256"] != bank_hash or result["split"] != "validation":
            raise ValueError(f"Validation manifest changed for {run}")
        checkpoint_hash = sha256_file(args.checkpoints / f"{run}.zip")
        if checkpoint_hash != result["checkpoint_sha256"]:
            raise ValueError(f"Wrong checkpoint for {run}")
        scores[run] = {
            **summarize_episodes(validation["tasks"], result["episodes"]),
            "checkpoint_sha256": checkpoint_hash, "goal_mode": result["goal_mode"],
        }
    best = min(scores, key=lambda run: (
        -scores[run]["macro_success"], scores[run]["outcomes"]["collision"], scores[run]["outcomes"]["timeout"],
        RUNS.index(run),
    ))
    result = {"validation_sha256": bank_hash, "selected": best, "scores": scores}
    with args.out.open("x", encoding="utf-8") as output:
        output.write(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
