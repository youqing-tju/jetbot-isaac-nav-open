"""Generate comparison figures from benchmarks/results/*.csv for reports.

Usage: python3 benchmarks/plot_results.py --results benchmarks/results --out benchmarks/results/figs
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

METRICS = [
    ("success", "Success rate"),
    ("duration", "Mean duration (s)"),
    ("path_length", "Mean path length (m)"),
    ("smoothness", "Trajectory smoothness |Δω|"),
]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results", default="benchmarks/results")
    p.add_argument("--out", default="benchmarks/results/figs")
    args = p.parse_args()

    frames = [pd.read_csv(f) for f in Path(args.results).glob("*.csv")]
    if not frames:
        raise SystemExit(f"No CSV files in {args.results}; run run_benchmark.py first")
    df = pd.concat(frames, ignore_index=True)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for col, title in METRICS:
        grouped = df.groupby("method")[col].mean()
        fig, ax = plt.subplots(figsize=(4, 3.5))
        grouped.plot.bar(ax=ax, color=["#4C78A8", "#F58518"][: len(grouped)])
        ax.set_title(title)
        ax.set_ylabel(title)
        ax.tick_params(axis="x", rotation=0)
        fig.tight_layout()
        fig.savefig(out / f"{col}.png", dpi=150)
        plt.close(fig)

    summary = df.groupby("method")[["success", "duration", "path_length", "smoothness"]].mean()
    summary.to_markdown(out / "summary.md")
    print(summary)
    print(f"Figures written to {out}")


if __name__ == "__main__":
    main()
