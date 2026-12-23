"""Build PPT-ready figures from the archived first L/L+D training run."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from matplotlib.ticker import FuncFormatter


REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from office_nav.fusion.ppo_history import export_stage_data


COLORS = {"L": "#2563EB", "L+D": "#D97706"}
OUTCOME_COLORS = {"success": "#16835D", "timeout": "#D99A25", "collision": "#C74440"}
STEP_FORMAT = FuncFormatter(lambda value, _: f"{value / 1_000_000:.1f}M")


def read_rows(path: Path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def number(row, key):
    value = row.get(key)
    return float(value) if value not in (None, "") else None


def moving_average(values, window=5):
    result = []
    for index in range(len(values)):
        chunk = values[max(0, index - window + 1) : index + 1]
        result.append(sum(chunk) / len(chunk))
    return result


def sha256(path: Path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def configure_style():
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.22,
            "grid.linewidth": 0.7,
            "legend.frameon": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def save(fig, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_metric(ax, grouped, model, metric, title, ylabel, average=True):
    rows = [row for row in grouped[model] if number(row, metric) is not None]
    x = [number(row, "total_timesteps") for row in rows]
    y = [number(row, metric) for row in rows]
    ax.plot(x, y, color=COLORS[model], alpha=0.18, linewidth=0.8)
    ax.plot(
        x,
        moving_average(y) if average else y,
        color=COLORS[model],
        linewidth=2.0,
        label=model,
    )
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.xaxis.set_major_formatter(STEP_FORMAT)


def training_pipeline(output: Path):
    fig, ax = plt.subplots(figsize=(13, 4.8), layout="constrained")
    ax.set_xlim(0, 13)
    ax.set_ylim(0, 5)
    ax.axis("off")
    boxes = [
        (0.25, 2.0, 2.05, 1.45, "Isaac Lab", "256 parallel envs\nRGB-D + lidar + state"),
        (2.85, 2.0, 2.05, 1.45, "Rollout", "42 steps per env\n10,752 samples"),
        (5.45, 2.0, 2.05, 1.45, "Feature extractor", "L: lidar + state\nL+D: + depth GRU 64D"),
        (8.05, 2.0, 2.05, 1.45, "Actor + critic", "L 160D / L+D 224D\n256D features, MLP 128 x 128"),
        (10.65, 2.0, 2.05, 1.45, "PPO update", "42 mini-batches x 256\n2 epochs, clip 0.2"),
    ]
    for index, (x, y, width, height, title, body) in enumerate(boxes):
        color = "#E8EFFA" if index < 2 else "#EAF4EF" if index < 4 else "#F8EDDF"
        patch = FancyBboxPatch(
            (x, y),
            width,
            height,
            boxstyle="round,pad=0.04,rounding_size=0.06",
            facecolor=color,
            edgecolor="#657185",
            linewidth=1.0,
        )
        ax.add_patch(patch)
        ax.text(x + width / 2, y + 1.02, title, ha="center", va="center", weight="bold")
        ax.text(x + width / 2, y + 0.52, body, ha="center", va="center", fontsize=9)
        if index < len(boxes) - 1:
            ax.annotate(
                "",
                xy=(x + width + 0.48, y + height / 2),
                xytext=(x + width + 0.08, y + height / 2),
                arrowprops={"arrowstyle": "->", "color": "#4B5563", "lw": 1.5},
            )
    ax.text(
        6.5,
        4.35,
        "Matched PPO training pipeline",
        ha="center",
        va="center",
        fontsize=16,
        weight="bold",
    )
    ax.text(
        6.5,
        0.85,
        "93 iterations | 999,936 environment steps | seed 1 | gamma 0.99 | GAE 0.95 | lr 3e-4",
        ha="center",
        va="center",
        fontsize=11,
    )
    ax.text(
        6.5,
        0.35,
        "L and L+D use the same tasks, rewards, action limits and optimization budget.",
        ha="center",
        va="center",
        fontsize=10,
        color="#4B5563",
    )
    save(fig, output)


def learning_curves(rows, output: Path):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["model"]].append(row)
    for model in grouped:
        grouped[model].sort(key=lambda row: number(row, "iteration"))

    fig, axes = plt.subplots(2, 2, figsize=(12, 7.5), layout="constrained")
    metrics = [
        ("ep_rew_mean", "Mean episode return", "Return"),
        ("ep_len_mean", "Mean episode length", "Steps"),
        ("explained_variance", "Value-function explained variance", "Explained variance"),
        ("fps", "Measured training throughput", "SB3 FPS"),
    ]
    for ax, (metric, title, ylabel) in zip(axes.flat, metrics):
        for model in ("L", "L+D"):
            plot_metric(ax, grouped, model, metric, title, ylabel)
    for ax in axes[-1]:
        ax.set_xlabel("Environment steps")
    axes[0, 0].legend(loc="best")
    fig.suptitle("PPO learning progress | raw values faint, 5-iteration moving average solid", fontsize=15, weight="bold")
    save(fig, output)


def optimization_diagnostics(rows, output: Path):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["model"]].append(row)
    for model in grouped:
        grouped[model].sort(key=lambda row: number(row, "iteration"))
    metrics = [
        ("approx_kl", "Approximate KL", "KL"),
        ("clip_fraction", "Clipped sample fraction", "Fraction"),
        ("value_loss", "Value loss", "Loss"),
        ("policy_gradient_loss", "Policy-gradient loss", "Loss"),
        ("entropy_loss", "Entropy loss", "SB3 entropy loss"),
        ("std", "Action distribution standard deviation", "Std"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(14, 7.4), layout="constrained")
    for ax, (metric, title, ylabel) in zip(axes.flat, metrics):
        for model in ("L", "L+D"):
            plot_metric(ax, grouped, model, metric, title, ylabel)
    for ax in axes[-1]:
        ax.set_xlabel("Environment steps")
    axes[0, 0].legend(loc="best")
    fig.suptitle("PPO optimization diagnostics", fontsize=15, weight="bold")
    fig.text(
        0.5,
        -0.015,
        "Diagnostic curves are not expected to decrease monotonically; final behavior is judged on held-out validation.",
        ha="center",
        fontsize=10,
        color="#4B5563",
    )
    save(fig, output)


def candidate_validation(rows, output: Path):
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.5), layout="constrained", sharey=True)
    for column, model in enumerate(("L", "L+D")):
        for row_index, split in enumerate(("dynamic", "v1")):
            ax = axes[row_index, column]
            selected = sorted(
                (row for row in rows if row["model"] == model and row["split"] == split),
                key=lambda row: number(row, "step"),
            )
            x = list(range(len(selected)))
            success = [number(row, "success_rate") for row in selected]
            timeout = [number(row, "timeout_rate") for row in selected]
            collision = [number(row, "collision_rate") for row in selected]
            ax.bar(x, success, color=OUTCOME_COLORS["success"], label="Exact success")
            ax.bar(x, timeout, bottom=success, color=OUTCOME_COLORS["timeout"], label="Timeout")
            bottom = [a + b for a, b in zip(success, timeout)]
            ax.bar(x, collision, bottom=bottom, color=OUTCOME_COLORS["collision"], label="Collision")
            for index, value in enumerate(success):
                if value > 0.08:
                    ax.text(index, value / 2, f"{value:.0%}", ha="center", va="center", color="white", weight="bold")
            ax.set_xticks(x, [f"{int(number(row, 'step') / 1000)}k" for row in selected])
            ax.set_ylim(0, 1.0)
            ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0], ["0%", "25%", "50%", "75%", "100%"])
            count = 7 if split == "dynamic" else 3
            ax.set_title(f"{model} | {split} validation ({count} episodes)")
            ax.set_xlabel("Checkpoint environment steps")
            if column == 0:
                ax.set_ylabel("Episode outcome fraction")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.035))
    fig.suptitle("Candidate selection preserves both progress and failure", fontsize=15, weight="bold", y=1.07)
    save(fig, output)


def final_dynamic_metrics(rows, output: Path):
    families = ["T0", "T1", "T2"]
    x = list(range(len(families)))
    width = 0.34
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2), layout="constrained")
    for model_index, model in enumerate(("L", "L+D")):
        selected = {
            row["family"]: row
            for row in rows
            if row["model"] == model and row["split"] == "dynamic"
        }
        offset = (model_index - 0.5) * width
        times = [number(selected[family], "mean_success_completion_time_s") for family in families]
        errors = [100 * number(selected[family], "mean_position_error_m") for family in families]
        axes[0].bar([value + offset for value in x], times, width, color=COLORS[model], label=model)
        axes[1].bar([value + offset for value in x], errors, width, color=COLORS[model], label=model)
    axes[0].set_title("Successful-episode completion time")
    axes[0].set_ylabel("Seconds")
    axes[1].set_title("Final position error")
    axes[1].set_ylabel("Centimeters")
    axes[1].axhline(3.0, color="#C74440", linestyle="--", linewidth=1.4)
    axes[1].text(2.42, 3.02, "3 cm tolerance", color="#C74440", ha="right", va="bottom")
    axes[1].set_ylim(0, 3.3)
    for ax in axes:
        ax.set_xticks(x, families)
        ax.set_xlabel("Task family")
    axes[0].legend(loc="best")
    fig.suptitle("Final checkpoint on dynamic validation | seed 1; T0 n=1, T1/T2 n=3", fontsize=14, weight="bold")
    save(fig, output)


def parallel_scaling(rows, output: Path):
    rows = sorted(rows, key=lambda row: number(row, "num_envs"))
    envs = [int(number(row, "num_envs")) for row in rows]
    throughput = [number(row, "env_steps_per_wall_s") for row in rows]
    fig, ax = plt.subplots(figsize=(9.5, 5.4), layout="constrained")
    ax.plot(envs, throughput, color="#2563EB", marker="o", linewidth=2.0)
    for x, y in zip(envs, throughput):
        ax.annotate(f"{y:.1f}", (x, y), xytext=(0, 8), textcoords="offset points", ha="center", fontsize=9)
    selected = envs.index(256)
    ax.scatter([256], [throughput[selected]], s=150, facecolor="#D97706", edgecolor="white", linewidth=1.5, zorder=4)
    ax.annotate(
        "Selected: 256 envs",
        (256, throughput[selected]),
        xytext=(30, -35),
        textcoords="offset points",
        arrowprops={"arrowstyle": "->", "color": "#4B5563"},
        weight="bold",
    )
    ax.set_title("Isaac Lab parallel scaling for temporal-depth PPO", fontsize=14, weight="bold")
    ax.set_xlabel("Number of parallel environments")
    ax.set_ylabel("Environment steps per wall-clock second")
    ax.set_xticks(envs)
    ax.set_ylim(0, max(throughput) * 1.18)
    save(fig, output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-root", type=Path, required=True)
    parser.add_argument(
        "--output-root",
        type=Path,
        default=REPO / "docs" / "results" / "2026-11-25-depth-temporal",
    )
    args = parser.parse_args()
    configure_style()
    result = export_stage_data(args.archive_root, args.output_root)
    data = args.output_root / "data"
    figures = args.output_root / "figures"
    training_rows = read_rows(data / "ppo_training_metrics.csv")

    training_pipeline(figures / "00_ppo_training_pipeline.png")
    learning_curves(training_rows, figures / "01_ppo_learning_curves.png")
    optimization_diagnostics(training_rows, figures / "02_ppo_optimization_diagnostics.png")
    candidate_validation(read_rows(data / "candidate_validation.csv"), figures / "03_candidate_validation.png")
    final_dynamic_metrics(read_rows(data / "final_task_family_metrics.csv"), figures / "04_final_dynamic_metrics.png")
    parallel_scaling(read_rows(data / "parallel_benchmark.csv"), figures / "05_parallel_scaling.png")

    generated = []
    for directory in (data, figures):
        for path in sorted(directory.iterdir()):
            if path.is_file():
                generated.append(
                    {
                        "path": path.relative_to(args.output_root).as_posix(),
                        "sha256": sha256(path),
                        "bytes": path.stat().st_size,
                    }
                )
    manifest = {
        "schema_version": 1,
        "source_archive_name": args.archive_root.name,
        "generator": "tools/visualization/plot_depth_first_training.py",
        "test_split_used": False,
        "counts": result["counts"],
        "sources": result["sources"],
        "generated_files": generated,
    }
    (args.output_root / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    print(json.dumps({"output": str(args.output_root), **result["counts"]}, indent=2))


if __name__ == "__main__":
    main()
