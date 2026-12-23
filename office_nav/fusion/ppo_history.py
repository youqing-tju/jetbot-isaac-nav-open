"""Extract small, reviewable PPO result tables from preserved run artifacts."""

from __future__ import annotations

import csv
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path


MODEL_LABELS = {"lidar": "L", "depth": "L+D"}
TRAINING_FIELDS = [
    "model",
    "iteration",
    "total_timesteps",
    "elapsed_s",
    "fps",
    "ep_len_mean",
    "ep_rew_mean",
    "approx_kl",
    "clip_fraction",
    "clip_range",
    "entropy_loss",
    "explained_variance",
    "learning_rate",
    "loss",
    "n_updates",
    "policy_gradient_loss",
    "std",
    "value_loss",
]
SUMMARY_FIELDS = [
    "success_rate",
    "collision_rate",
    "timeout_rate",
    "mean_position_error_m",
    "mean_abs_heading_error_deg",
    "mean_success_completion_time_s",
    "min_clearance_m",
]
EPISODE_FIELDS = [
    "task_id",
    "family",
    "seed",
    "phase",
    "success",
    "collision",
    "timeout",
    "steps",
    "episode_time_s",
    "completion_time_s",
    "position_error_m",
    "heading_error_deg",
    "min_clearance_m",
]


def parse_sb3_iterations(text: str) -> list[dict]:
    """Parse SB3's human-readable tables without losing missing early metrics."""
    rows = []
    current = None
    section = None
    awaiting_iteration = False
    time_buffer = {}

    def flush():
        if current is not None:
            rows.append(dict(current))

    for line in text.splitlines():
        stripped = line.strip()
        if not (stripped.startswith("|") and stripped.endswith("|")):
            continue
        cells = [cell.strip() for cell in stripped[1:-1].split("|")]
        if len(cells) != 2:
            continue
        name, value = cells
        if name.endswith("/") and not value:
            section = name[:-1]
            if section == "time":
                awaiting_iteration = True
                time_buffer = {}
            continue
        if section is None or not name or not re.fullmatch(
            r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?", value
        ):
            continue
        number = float(value)
        if section == "time":
            key = {"total_timesteps": "total_timesteps", "time_elapsed": "elapsed_s"}.get(
                name, name
            )
            value = int(number) if name in ("total_timesteps", "n_updates") else number
            if name == "iterations":
                flush()
                current = {"iteration": int(number), **time_buffer}
                awaiting_iteration = False
                time_buffer = {}
            elif awaiting_iteration:
                time_buffer[key] = value
            elif current is not None:
                current[key] = value
            continue
        if current is None:
            continue
        key = name
        current[key] = int(number) if name in ("total_timesteps", "n_updates") else number
    flush()
    return rows


def parse_sb3_json_progress(
    text: str, parent_steps: int, rollout_size: int, n_epochs: int
) -> list[dict]:
    """Merge JSONL logger sections while correcting SB3's delayed train dump."""
    records = [json.loads(line) for line in text.splitlines() if line.strip()]
    train_records = [record for record in records if "train/n_updates" in record]
    if not train_records or "time/iterations" not in train_records[-1]:
        raise ValueError("Final flushed PPO train section is required")
    final_train = train_records[-1]
    update_origin = int(final_train["train/n_updates"]) - int(
        final_train["time/iterations"]
    ) * n_epochs
    rows = defaultdict(dict)
    for record in records:
        iteration = record.get("time/iterations")
        if iteration is not None and any(key.startswith("rollout/") for key in record):
            row = rows[int(iteration)]
            row["iteration"] = int(iteration)
            for key, value in record.items():
                if key.startswith("rollout/"):
                    row[key.removeprefix("rollout/")] = value
                elif key in {"time/fps", "time/time_elapsed", "time/total_timesteps"}:
                    row[key.removeprefix("time/")] = value
        if "train/n_updates" in record:
            train_iteration = (int(record["train/n_updates"]) - update_origin) // n_epochs
            if train_iteration < 1:
                raise ValueError("PPO update origin is inconsistent with train metrics")
            row = rows[train_iteration]
            row["iteration"] = train_iteration
            row["total_timesteps"] = parent_steps + train_iteration * rollout_size
            for key, value in record.items():
                if key.startswith("train/"):
                    row[key.removeprefix("train/")] = value
    return [dict(rows[index]) for index in sorted(rows)]


def candidate_validation_rows(selection: dict) -> list[dict]:
    if selection.get("test_split_accessed") is not False:
        raise ValueError("Candidate selection must certify no test split access")
    rows = []
    for candidate in selection["candidates"]:
        for split in ("dynamic", "v1"):
            summary = candidate[f"{split}_summary"]
            rows.append(
                {
                    "model": MODEL_LABELS[selection["mode"]],
                    "step": candidate["step"],
                    "split": split,
                    **{field: summary.get(field) for field in SUMMARY_FIELDS},
                }
            )
    return rows


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=fields, extrasaction="ignore", lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(rows)


def _mean(values):
    values = list(values)
    return sum(values) / len(values) if values else None


def _family_rows(episodes: list[dict]) -> list[dict]:
    groups = defaultdict(list)
    for episode in episodes:
        groups[(episode["model"], episode["split"], episode["family"])].append(episode)
    rows = []
    for (model, split, family), items in sorted(groups.items()):
        successes = [item for item in items if item["success"]]
        rows.append(
            {
                "model": model,
                "split": split,
                "family": family,
                "count": len(items),
                "success_count": len(successes),
                "collision_count": sum(bool(item["collision"]) for item in items),
                "timeout_count": sum(bool(item["timeout"]) for item in items),
                "mean_success_completion_time_s": _mean(
                    item["completion_time_s"] for item in successes
                ),
                "mean_position_error_m": _mean(item["position_error_m"] for item in items),
                "mean_abs_heading_error_deg": _mean(
                    abs(item["heading_error_deg"]) for item in items
                ),
                "min_clearance_m": min(item["min_clearance_m"] for item in items),
            }
        )
    return rows


def export_stage_data(archive_root, output_root) -> dict:
    """Export training, validation and benchmark CSVs; never consume test tasks."""
    archive_root = Path(archive_root)
    output_root = Path(output_root)
    fusion = archive_root / "runs" / "fusion"
    sources = []

    def read_json(path: Path):
        sources.append(
            {"path": path.relative_to(archive_root).as_posix(), "sha256": _sha256(path)}
        )
        return json.loads(path.read_text(encoding="utf-8"))

    training_rows = []
    candidate_rows = []
    episode_rows = []
    for mode in ("lidar", "depth"):
        run = fusion / f"pretrain_{mode}_s1"
        log_path = run / "train.log"
        sources.append(
            {"path": log_path.relative_to(archive_root).as_posix(), "sha256": _sha256(log_path)}
        )
        for row in parse_sb3_iterations(log_path.read_text(encoding="utf-8")):
            training_rows.append({"model": MODEL_LABELS[mode], **row})

        selection = read_json(run / "candidate_selection.json")
        candidate_rows.extend(candidate_validation_rows(selection))
        selected_step = selection["selected_step"]
        for split in ("dynamic", "v1"):
            report = read_json(run / f"eval_{split}_{selected_step}.json")
            if report.get("test_split_accessed") is not False:
                raise ValueError("Evaluation report must certify no test split access")
            if Path(report["task_file"]).stem != f"{split}_validation":
                raise ValueError("Only the matching validation report can be exported")
            for episode in report["episodes"]:
                episode_rows.append(
                    {
                        "model": MODEL_LABELS[mode],
                        "model_steps": report["model_steps"],
                        "split": split,
                        **{field: episode[field] for field in EPISODE_FIELDS},
                    }
                )

    benchmark_rows = []
    for path in sorted(fusion.glob("benchmark_depth*_*/throughput.json")):
        throughput = read_json(path)
        benchmark_rows.append(
            {
                "model": MODEL_LABELS[throughput["mode"]],
                "num_envs": throughput["num_envs"],
                "steps": throughput["steps"],
                "elapsed_s": throughput["elapsed_s"],
                "env_steps_per_wall_s": throughput["env_steps_per_wall_s"],
            }
        )
    benchmark_rows.sort(key=lambda row: row["num_envs"])

    data_dir = output_root / "data"
    _write_csv(data_dir / "ppo_training_metrics.csv", training_rows, ["model", *TRAINING_FIELDS[1:]])
    _write_csv(
        data_dir / "candidate_validation.csv",
        candidate_rows,
        ["model", "step", "split", *SUMMARY_FIELDS],
    )
    _write_csv(
        data_dir / "final_evaluation_episodes.csv",
        episode_rows,
        ["model", "model_steps", "split", *EPISODE_FIELDS],
    )
    family_rows = _family_rows(episode_rows)
    _write_csv(
        data_dir / "final_task_family_metrics.csv",
        family_rows,
        [
            "model",
            "split",
            "family",
            "count",
            "success_count",
            "collision_count",
            "timeout_count",
            "mean_success_completion_time_s",
            "mean_position_error_m",
            "mean_abs_heading_error_deg",
            "min_clearance_m",
        ],
    )
    _write_csv(
        data_dir / "parallel_benchmark.csv",
        benchmark_rows,
        ["model", "num_envs", "steps", "elapsed_s", "env_steps_per_wall_s"],
    )
    return {
        "counts": {
            "training_iterations": len(training_rows),
            "candidate_rows": len(candidate_rows),
            "evaluation_episodes": len(episode_rows),
            "benchmark_runs": len(benchmark_rows),
        },
        "sources": sources,
    }
