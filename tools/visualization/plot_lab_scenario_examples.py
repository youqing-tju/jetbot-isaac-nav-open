"""Draw a task from each Lab split and family without opening frozen test cases."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
import numpy as np

from office_nav.fusion.randomized_tasks import FAMILIES, generate_bank, read_bank


def draw_case(axes, task, layout):
    xmin, ymin, xmax, ymax = layout["bounds"]
    axes.set(xlim=(xmin, xmax), ylim=(ymin, ymax), aspect="equal")
    axes.grid(color="#e0e7ed", linewidth=.4)
    axes.tick_params(labelsize=8)
    axes.set_axisbelow(True)
    for x, y, right, top in layout["boxes"]:
        axes.add_patch(Rectangle((x,y), right-x, top-y, color="#53626a", alpha=.77))
    if task["cart"]:
        a, b, c, d = task["cart"]["swept_xy_bounds"]
        axes.add_patch(Rectangle((a,b), c-a, d-b, color="#d28c15", alpha=.4))
    if task["obstacle"]:
        x, y, _ = task["obstacle"]["center"]
        w, h, _ = task["obstacle"]["size"]
        axes.add_patch(Rectangle((x-w/2,y-h/2), w, h, color="#bd4567"))
    axes.plot(*np.asarray(task["open_route_xy"]).T, color="#33816f", linewidth=1.55)
    axes.plot(*np.asarray(task["reference_xy"]).T, color="#236aa4", linewidth=1.4, linestyle="--")
    axes.scatter(*task["start_xy"], color="#236aa4", marker="o", s=16, zorder=4)
    axes.scatter(*task["goal_xy"], color="#236aa4", marker="D", s=19, zorder=4)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suites", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    font = Path("C:/Windows/Fonts/msyh.ttc")
    if font.is_file():
        font_manager.fontManager.addfont(font)
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=font).get_name()
        plt.rcParams["axes.unicode_minus"] = False
    banks = [read_bank(args.suites / f"{role}.json", expected_split=role)
             for role in ("train", "validation")]
    banks.append(generate_bank("test", seed=2026120599, per_family=2))
    captions = ("Parallel training", "Development validation", "Unseen layout example")
    titles = ("Clear route and stop", "Low box", "Cart", "Two obstacles", "Multi-stage route")
    figure, axes = plt.subplots(3, 5, figsize=(13.9, 6.0), layout="constrained")
    figure.suptitle("Lightweight Lab randomized task examples", fontsize=16)
    for index, bank in enumerate(banks):
        for j, family in enumerate(FAMILIES):
            task = next(task for task in bank["tasks"] if task["family"] == family)
            panel = axes[index, j]
            draw_case(panel, task, bank["layouts"][task["layout_id"]])
            if index == 0:
                panel.set_title(titles[j], fontsize=11)
            if j == 0:
                panel.set_ylabel(captions[index], fontsize=10)
            if index == 2:
                panel.set_xlabel("X (m)", fontsize=9)
    figure.legend(handles=(
        Line2D([], [], color="#236aa4", ls="--", label="Static map route"),
        Line2D([], [], color="#33816f", label="Geometrically traversable route"),
        Patch(color="#bd4567", label="Low box"),
        Patch(color="#d28c15", alpha=.4, label="Cart swept area"),
    ), loc="outside lower center", ncols=4)
    figure.savefig(args.out, dpi=165)
    plt.close(figure)


if __name__ == "__main__":
    main()
