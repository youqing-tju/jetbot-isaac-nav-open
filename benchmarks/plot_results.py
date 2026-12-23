"""对比实验出图：读取 benchmarks/results/*.csv，生成报告用对比图。

用法: python3 benchmarks/plot_results.py --results benchmarks/results --out benchmarks/results/figs
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

METRICS = [
    ("success", "成功率"),
    ("duration", "平均耗时 (s)"),
    ("path_length", "平均路径长度 (m)"),
    ("smoothness", "轨迹平滑度 |Δω|"),
]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results", default="benchmarks/results")
    p.add_argument("--out", default="benchmarks/results/figs")
    args = p.parse_args()

    frames = [pd.read_csv(f) for f in Path(args.results).glob("*.csv")]
    if not frames:
        raise SystemExit(f"{args.results} 下没有 CSV，先跑 run_benchmark.py")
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
    print(f"图表输出到 {out}")


if __name__ == "__main__":
    main()
