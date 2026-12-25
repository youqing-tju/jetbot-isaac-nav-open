"""Plot the actual wheel-policy preview against the same static Office reference."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Rectangle
import numpy as np


def episode_path(path):
    with path.open(encoding="utf-8") as source:
        return np.asarray([json.loads(line)["xy"] for line in source])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--review", type=Path, required=True)
    parser.add_argument("--traces", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    font = Path("C:/Windows/Fonts/msyh.ttc")
    if font.is_file():
        font_manager.fontManager.addfont(font)
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=font).get_name()
        plt.rcParams["axes.unicode_minus"] = False
    review = json.loads(args.review.read_text(encoding="utf-8"))
    metadata = json.loads((args.inputs / "office_orthographic.json").read_text(encoding="utf-8"))
    image = plt.imread(args.inputs / "office_orthographic.png")
    fig, (west, pair) = plt.subplots(1, 2, figsize=(10.5, 5.5), layout="constrained")
    fig.suptitle("Initial guided weights · Office closed-loop preview", fontsize=15)
    for axes in (west, pair):
        axes.imshow(image, extent=metadata["extent_world_xy_m"], alpha=.52)
        axes.set_aspect("equal")
        axes.set_xlabel("X (m)")
        axes.set_ylabel("Y (m)")
    long = review["long_route"]
    west.plot(*np.asarray(long["static_reference_xy"]).T, color="#1d588c", lw=2, ls="--", label="Static map guidance")
    path = episode_path(args.traces / f"{long['id']}.jsonl")
    west.plot(*path.T, color="#a8322e", lw=2.2, label="Measured PPO trajectory")
    west.scatter(*path[-1], s=48, color="#a8322e", marker="x", zorder=5, label="Collision")
    a,b,c,d = long["cart"]["swept_xy_bounds"]
    west.add_patch(Rectangle((a,b), c-a, d-b, alpha=.35, color="#d78c1d", label="Cart swept area"))
    west.set(xlim=(-4.02,-2.37), ylim=(-8.94,-6.66), title="Long task start · furniture collision at 7.0 s")
    west.legend(loc="upper right", fontsize=9)

    box_pair = review["box_pair"]
    pair.plot(*np.asarray(box_pair["static_reference_xy"]).T, color="#1d588c", lw=2, ls="--", label="Shared guidance")
    for box in box_pair["variants"]:
        a,b,c,d = box["xy_bounds"]
        pair.add_patch(Rectangle((a,b), c-a, d-b, fill=False, edgecolor="#96375e", linewidth=1.2))
    for suffix, color, style, label in (
        ("RIGHT","#0a7062","-","Right side only"), ("LEFT","#af3972","--","Left side only"), ("EMPTY","#ad5720",":","No box")
    ):
        path = episode_path(args.traces / f"OFFICE-REVIEW-BOX-{suffix}.jsonl")
        pair.plot(*path.T, color=color, lw=2.2, ls=style, label=label)
        pair.scatter(*path[-1], s=40, color=color, marker="x", zorder=5)
    pair.set(xlim=(.22,1.63), ylim=(-6.35,-4.49), title="With and without box · cabinet collision at 2.3 s in both")
    pair.legend(loc="upper left", fontsize=9)
    fig.savefig(args.out, dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    main()
