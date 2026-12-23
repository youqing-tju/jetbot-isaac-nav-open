"""Build a compact, hash-tracked PPT data package from V1 fine-tuning evidence."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from office_nav.fusion.ppo_history import parse_sb3_json_progress
from office_nav.fusion.tasks import load_tasks, localize_task


MODEL_LABELS = {"lidar": "L", "depth": "L+D"}
OUTCOMES = ("success", "collision", "timeout", "safe_stop")
REWARDS = ("progress", "time", "smoothness", "heading", "collision", "success")
COLORS = ("#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Sources:
    def __init__(self, repo: Path):
        self.repo = repo
        self.rows = {}

    def add(self, path: Path):
        path = Path(path)
        try:
            name = path.relative_to(self.repo).as_posix()
        except ValueError:
            name = str(path)
        self.rows[name] = {"path": name, "sha256": _sha256(path), "bytes": path.stat().st_size}

    def json(self, path: Path):
        self.add(path)
        return json.loads(path.read_text(encoding="utf-8"))

    def trace(self, repo: Path, episode: dict):
        path = Path(episode["trace_file"])
        path = path if path.is_absolute() else repo / path
        self.add(path)
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _write_csv(path: Path, rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    if not fields:
        raise ValueError(f"No rows for {path}")
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _save(fig, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _episode(report: dict, task_id: str) -> dict:
    return next(item for item in report["episodes"] if item["task_id"] == task_id)


def _downsample(rows: list[dict], limit: int = 120):
    stride = max(1, len(rows) // limit)
    selected = rows[::stride]
    if selected[-1] is not rows[-1]:
        selected.append(rows[-1])
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    runs = args.runs_root.resolve()
    repo = runs.parent.parent
    output = args.output_root.resolve()
    data_dir = output / "data"
    figures = output / "figures"
    sources = Sources(repo)
    modes = [
        mode
        for mode in ("lidar", "depth")
        if (runs / f"finetune_v1_{mode}_s1/candidate_selection.json").is_file()
    ]
    if not modes:
        raise ValueError("No completed candidate selection was found")

    ppo_rows = []
    family_rows = []
    candidate_rows = []
    resource_rows = []
    selections = {}
    for mode in modes:
        run = runs / f"finetune_v1_{mode}_s1"
        config = sources.json(run / "config.json")
        progress_path = run / "evidence/progress.json"
        sources.add(progress_path)
        parsed = parse_sb3_json_progress(
            progress_path.read_text(encoding="utf-8"),
            int(config["parent_steps"]),
            int(config["rollout_size"]),
            int(config["n_epochs"]),
        )
        for row in parsed:
            ppo_rows.append({"model": MODEL_LABELS[mode], **row})
        episodes_path = run / "evidence/episodes.jsonl"
        sources.add(episodes_path)
        episodes = [
            json.loads(line)
            for line in episodes_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        for family in ("T0", "T1", "T2", "V1", "C1"):
            items = [row for row in episodes if row["family"] == family]
            row = {
                "model": MODEL_LABELS[mode],
                "family": family,
                "count": len(items),
                **{
                    f"{outcome}_count": sum(item["outcome"] == outcome for item in items)
                    for outcome in OUTCOMES
                },
            }
            for name in REWARDS:
                row[f"reward_{name}_mean"] = float(
                    np.mean([item[f"reward_{name}"] for item in items])
                )
            family_rows.append(row)
        selection = sources.json(run / "candidate_selection.json")
        selections[mode] = selection
        for candidate in selection["candidates"]:
            for split in ("dynamic", "v1", "composite"):
                report_path = Path(candidate["reports"][split])
                report_path = report_path if report_path.is_absolute() else repo / report_path
                sources.add(report_path)
                summary = candidate[split]["summary"]
                candidate_rows.append(
                    {
                        "model": MODEL_LABELS[mode],
                        "step": candidate["step"],
                        "split": split,
                        "count": candidate[split]["task_count"],
                        "dynamic_retained": candidate["dynamic_retained"],
                        **{
                            key: summary.get(key)
                            for key in (
                                "success_count",
                                "collision_count",
                                "timeout_count",
                                "safe_stop_count",
                                "mean_position_error_m",
                                "mean_success_completion_time_s",
                                "min_clearance_m",
                            )
                        },
                    }
                )
        gpu_path = run / "gpu_samples.csv"
        sources.add(gpu_path)
        for sample, line in enumerate(gpu_path.read_text(encoding="utf-8").splitlines()):
            utilization, memory, *_ = [value.strip() for value in line.split(",")]
            resource_rows.append(
                {
                    "model": MODEL_LABELS[mode],
                    "sample_s": sample,
                    "gpu_utilization_pct": float(utilization.rstrip(" %")),
                    "gpu_memory_mib": float(memory.rstrip(" MiB")),
                }
            )

    _write_csv(data_dir / "ppo_metrics.csv", ppo_rows)
    _write_csv(data_dir / "training_family_metrics.csv", family_rows)
    _write_csv(data_dir / "candidate_validation.csv", candidate_rows)
    _write_csv(data_dir / "resource_metrics.csv", resource_rows)

    fig, axes = plt.subplots(2, 4, figsize=(17, 7.5))
    metrics = (
        ("ep_rew_mean", "Rollout return", 1),
        ("approx_kl", "Approximate KL", 2),
        ("clip_fraction", "Clip fraction", 2),
        ("loss", "PPO loss", 2),
        ("learning_rate", "Learning rate", 2),
        ("fps", "Environment steps / s", 1),
    )
    for axis, (key, title, section) in zip(axes.flat, metrics):
        for index, mode in enumerate(modes):
            rows = [row for row in ppo_rows if row["model"] == MODEL_LABELS[mode] and key in row]
            iterations = [row["iteration"] for row in rows if section == 2 or "ep_rew_mean" in row]
            rows = [row for row in rows if section == 2 or "ep_rew_mean" in row]
            axis.plot(iterations, [row[key] for row in rows], marker="o", ms=2.5, label=MODEL_LABELS[mode], color=COLORS[index])
        axis.set_title(title)
        axis.set_xlabel("Fine-tuning iteration")
        axis.grid(alpha=0.25)
    for axis, key, title in (
        (axes.flat[6], "gpu_utilization_pct", "GPU utilization"),
        (axes.flat[7], "gpu_memory_mib", "GPU memory (MiB)"),
    ):
        for index, mode in enumerate(modes):
            rows = [row for row in resource_rows if row["model"] == MODEL_LABELS[mode]]
            axis.plot([row["sample_s"] for row in rows], [row[key] for row in rows], color=COLORS[index], label=MODEL_LABELS[mode])
        axis.set_title(title)
        axis.set_xlabel("Wall sample (s)")
        axis.grid(alpha=0.25)
    for axis in axes.flat:
        axis.label_outer()
    axes.flat[0].legend()
    fig.suptitle("V1 mixed fine-tuning: PPO, throughput and resources (seed 1)")
    fig.tight_layout()
    _save(fig, figures / "01_ppo_learning_curves.png")

    families = ("T0", "T1", "T2", "V1", "C1")
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))
    width = 0.18
    for outcome_index, outcome in enumerate(OUTCOMES):
        values = []
        for family in families:
            row = next(row for row in family_rows if row["model"] == "L+D" and row["family"] == family)
            values.append(100 * row[f"{outcome}_count"] / row["count"])
        axes[0].bar(np.arange(len(families)) + (outcome_index - 1.5) * width, values, width, label=outcome, color=COLORS[outcome_index])
    axes[0].set_xticks(np.arange(len(families)), families)
    axes[0].set_ylabel("Episodes (%)")
    axes[0].set_title("Training terminal outcomes")
    axes[0].legend(ncol=2)
    for reward_index, reward in enumerate(REWARDS):
        values = [
            next(row for row in family_rows if row["model"] == "L+D" and row["family"] == family)[f"reward_{reward}_mean"]
            for family in families
        ]
        axes[1].bar(np.arange(len(families)) + (reward_index - 2.5) * 0.13, values, 0.13, label=reward, color=COLORS[reward_index])
    axes[1].set_xticks(np.arange(len(families)), families)
    axes[1].set_ylabel("Mean signed reward contribution")
    axes[1].set_title("Reward components; failures retained")
    axes[1].legend(ncol=2, fontsize=8)
    fig.tight_layout()
    _save(fig, figures / "02_training_behavior.png")

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for mode_index, mode in enumerate(modes):
        rows = [row for row in candidate_rows if row["model"] == MODEL_LABELS[mode]]
        for axis, key, title in zip(
            axes.flat,
            ("success_count", "collision_count", "timeout_count", "safe_stop_count"),
            ("Exact success", "Collision", "Timeout", "Safe stop (not success)"),
        ):
            for split_index, split in enumerate(("dynamic", "v1", "composite")):
                split_rows = [row for row in rows if row["split"] == split]
                axis.plot(
                    [row["step"] for row in split_rows],
                    [row[key] for row in split_rows],
                    marker=("o", "s", "^")[split_index],
                    linestyle=("-", "--", "-.")[split_index],
                    label=f"{MODEL_LABELS[mode]} {split}",
                    color=COLORS[mode_index * 3 + split_index],
                )
            axis.set_title(title)
            axis.set_xlabel("Total model steps")
            axis.set_ylabel("Tasks")
            axis.grid(alpha=0.25)
    axes.flat[0].legend(fontsize=8)
    fig.suptitle("Five checkpoints on identical dynamic/V1/C1 validation")
    fig.tight_layout()
    _save(fig, figures / "03_candidate_validation.png")

    representative_rows = []
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    for row_index, (split, task_id) in enumerate((("dynamic", "T2-V02"), ("composite", "C1-V02"))):
        traces = {}
        for mode in modes:
            selected_step = selections[mode]["selected_step"]
            parent = sources.json(runs / f"v1_parent_baseline/{mode}/eval_parent_{split}.json")
            final = sources.json(runs / f"finetune_v1_{mode}_s1/eval_{selected_step}_{split}.json")
            for source, report in (("parent", parent), ("finetuned", final)):
                episode = _episode(report, task_id)
                trace = sources.trace(repo, episode)
                traces[f"{mode}_{source}"] = trace
                for item in _downsample(trace):
                    representative_rows.append(
                        {
                            "model": MODEL_LABELS[mode],
                            "source": source,
                            "split": split,
                            "task_id": task_id,
                            **item,
                        }
                    )
        task_file = repo / f"office_nav/configs/fusion/{split}_validation.json"
        sources.add(task_file)
        task = next(task for task in load_tasks(task_file) if task.id == task_id)
        local = localize_task(task)
        for mode_index, mode in enumerate(modes):
            for source_index, source in enumerate(("parent", "finetuned")):
                trace = traces[f"{mode}_{source}"]
                label = f"{MODEL_LABELS[mode]} {source}"
                color = COLORS[mode_index * 2 + source_index]
                axes[row_index, 0].plot([r["x_m"] for r in trace], [r["y_m"] for r in trace], label=label, color=color)
                for side, side_color in (("left", "#0072B2"), ("right", "#D55E00")):
                    line_style = "-" if source == "parent" else "--"
                    axes[row_index, 1].plot([r["step"] for r in trace], [r[f"target_{side}_wheel_rad_s"] for r in trace], line_style, color=side_color, alpha=0.65 if source == "parent" else 1.0, label=f"{label} {side} target")
                    axes[row_index, 1].plot([r["step"] for r in trace], [r[f"actual_{side}_wheel_rad_s"] for r in trace], ":", color=side_color, alpha=0.45 if source == "parent" else 0.85, label=f"{label} {side} actual")
                axes[row_index, 2].plot([r["step"] for r in trace], [r["clearance_m"] for r in trace], label=label, color=color)
        if local["obstacle"] is not None:
            center = local["obstacle"]["center"]
            size = local["obstacle"]["size"]
            axes[row_index, 0].add_patch(plt.Rectangle((center[0] - size[0] / 2, center[1] - size[1] / 2), size[0], size[1], color="#CC0000", alpha=0.25, label="low obstacle"))
        axes[row_index, 0].scatter([0], [0], marker="o", color="black", label="start")
        axes[row_index, 0].scatter([local["goal_xy"][0]], [local["goal_xy"][1]], marker="*", color="#009E73", label="goal")
        axes[row_index, 0].set_title(f"{task_id} XY trajectory")
        axes[row_index, 0].set_aspect("equal", adjustable="datalim")
        axes[row_index, 0].set_xlabel("x (m)")
        axes[row_index, 0].set_ylabel("y (m)")
        axes[row_index, 1].set_title(f"{task_id} target / actual wheel speed")
        axes[row_index, 2].set_title(f"{task_id} clearance")
        for axis in axes[row_index]:
            axis.grid(alpha=0.25)
        axes[row_index, 1].set_xlabel("Step")
        axes[row_index, 1].set_ylabel("rad/s")
        axes[row_index, 2].set_xlabel("Step")
        axes[row_index, 2].set_ylabel("m")
        axes[row_index, 0].legend(fontsize=7)
    axes[0, 1].legend(fontsize=6, ncol=2)
    axes[0, 2].legend(fontsize=8)
    fig.tight_layout()
    _save(fig, figures / "04_behavior_traces.png")
    _write_csv(data_dir / "representative_traces.csv", representative_rows)

    ablation_rows = []
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    image = None
    for split_index, split in enumerate(("v1", "composite")):
        for source_index, source in enumerate(("parent", "finetuned")):
            for condition_index, condition in enumerate(("normal", "invalid")):
                base = runs / f"v1_depth_ablation/diagnostics/{source}_{split}_{condition}"
                report = sources.json(base.with_suffix(".json"))
                episode = report["episodes"][0]
                trace = sources.trace(repo, episode)
                depth_path = Path(episode["depth_file"])
                depth_path = depth_path if depth_path.is_absolute() else repo / depth_path
                sources.add(depth_path)
                with np.load(depth_path, allow_pickle=False) as data:
                    events = data["events"].tolist()
                    index = events.index("near_obstacle") if "near_obstacle" in events else events.index("terminal")
                    depth = data["depth_m"][index]
                    valid = data["valid_mask"][index]
                axis = axes[split_index, source_index * 2 + condition_index]
                image = axis.imshow(np.where(valid, depth, np.nan), vmin=0.0, vmax=3.0, cmap="viridis")
                outcome = episode["outcome"]
                axis.set_title(f"{source} {split} {condition}\n{outcome}, {len(trace)} steps", fontsize=10)
                axis.set_xticks([])
                axis.set_yticks([])
                ablation_rows.append(
                    {
                        "source": source,
                        "split": split,
                        "condition": condition,
                        "task_id": episode["task_id"],
                        "outcome": outcome,
                        "steps": len(trace),
                        "position_error_m": episode["position_error_m"],
                        "min_clearance_m": episode["min_clearance_m"],
                        "mean_abs_action_difference": float(np.mean([abs(row["action_left"] - row["action_right"]) for row in trace])),
                        "candidate_selection_eligible": report["candidate_selection_eligible"],
                        "depth_event": events[index],
                    }
                )
    fig.suptitle("Raw depth near-obstacle frames; invalidation is diagnostic only")
    fig.colorbar(image, ax=axes.ravel().tolist(), shrink=0.75, label="depth (m)")
    _save(fig, figures / "05_depth_ablation.png")
    _write_csv(data_dir / "depth_ablation.csv", ablation_rows)

    selected = selections["depth"]
    readme = f"""# V1 Mixed Fine-Tuning Results

This package contains derived train/validation evidence for L+D only, seed 1. The earlier L run is retained as an external control and is not part of candidate selection.

- Added steps: 247296; final model steps: 1247232; PPO iterations: 23.
- Selected diagnostic checkpoint: {selected['selected_step']}.
- Dynamic retention: 7/7, zero collision and zero timeout for the final checkpoint.
- V1: 0/3 exact success, 3/3 collision. C1: 0/3 exact success, 3/3 collision.
- Stage acceptance: {str(selected['stage_pass']).lower()}; no best.zip was generated.
- Depth invalidation is diagnostic only and never participates in candidate selection.
- No frozen test split, final test, Office fine-tuning, video generation or physical deployment was used.

Figures 01-05 cover PPO/resources, training outcomes/rewards, five-candidate validation, representative behavior and depth invalidation. CSV files are compact derived data; complete weights, JSONL, traces and NPZ remain in runs/ or the delivery archive. All results are from one seed and must not be presented as general statistical evidence.
"""
    output.mkdir(parents=True, exist_ok=True)
    (output / "README.md").write_text(readme, encoding="utf-8")
    generated = []
    for path in sorted(output.rglob("*")):
        if path.is_file() and path.name != "manifest.json":
            generated.append(
                {
                    "path": path.relative_to(output).as_posix(),
                    "sha256": _sha256(path),
                    "bytes": path.stat().st_size,
                }
            )
    manifest = {
        "schema_version": 1,
        "seed": 1,
        "modes": modes,
        "stage_pass": selected["stage_pass"],
        "selected_step": selected["selected_step"],
        "test_split_accessed": False,
        "sources": list(sources.rows.values()),
        "generated": generated,
    }
    (output / "manifest.json").write_text(
        json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(f"V1_RESULT_PACKAGE {output} files={len(generated)} sources={len(sources.rows)}")


if __name__ == "__main__":
    main()
