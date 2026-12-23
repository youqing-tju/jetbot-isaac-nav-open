"""Build a Nav2 occupancy map from the frozen Office collider snapshot."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


def rasterize_colliders(data, *, resolution=0.05, margin=0.0):
    if resolution <= 0 or margin < 0:
        raise ValueError("Map resolution must be positive and margin non-negative")
    floor = data["room_floor"]
    xmin = float(floor["min"][0]) - margin
    ymin = float(floor["min"][1]) - margin
    xmax = float(floor["max"][0]) + margin
    ymax = float(floor["max"][1]) + margin
    width = math.ceil((xmax - xmin) / resolution)
    height = math.ceil((ymax - ymin) / resolution)
    x = xmin + resolution * (0.5 + np.arange(width))
    y = ymin + resolution * (0.5 + np.arange(height))
    occupied = np.zeros((height, width), dtype=bool)
    half_cell = resolution / 2.0
    for item in data["objects"]:
        low, high = item["min"], item["max"]
        occupied |= (
            (x[None, :] >= low[0] - half_cell)
            & (x[None, :] <= high[0] + half_cell)
            & (y[:, None] >= low[1] - half_cell)
            & (y[:, None] <= high[1] + half_cell)
        )
    return occupied, [xmin, ymin], resolution


def build_map(colliders_path, output_dir, *, resolution=0.05, margin=0.0):
    colliders_path = Path(colliders_path)
    output_dir = Path(output_dir)
    data = json.loads(colliders_path.read_text(encoding="utf-8"))
    occupied, origin, resolution = rasterize_colliders(
        data, resolution=resolution, margin=margin,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    image = np.flipud(np.where(occupied, 0, 254)).astype(np.uint8)
    pgm = output_dir / "office_nav.pgm"
    yaml_path = output_dir / "office_nav.yaml"
    pgm.write_bytes(
        f"P5\n{occupied.shape[1]} {occupied.shape[0]}\n255\n".encode("ascii") + image.tobytes()
    )
    yaml_path.write_text(
        f"image: {pgm.name}\n"
        f"resolution: {resolution}\n"
        f"origin: [{origin[0]}, {origin[1]}, 0.0]\n"
        "negate: 0\noccupied_thresh: 0.65\nfree_thresh: 0.196\nmode: trinary\n",
        encoding="utf-8",
    )
    metadata = {
        "scene_sha256": data["scene_sha256"],
        "colliders_sha256": hashlib.sha256(colliders_path.read_bytes()).hexdigest(),
        "collider_count": len(data["objects"]),
        "resolution": resolution,
        "origin": origin,
        "width": occupied.shape[1],
        "height": occupied.shape[0],
        "occupied_cells": int(occupied.sum()),
        "free_cells": int((~occupied).sum()),
    }
    (output_dir / "office_nav.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8",
    )
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("colliders", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--resolution", type=float, default=0.05)
    parser.add_argument("--margin", type=float, default=0.0)
    args = parser.parse_args()
    print(json.dumps(build_map(
        args.colliders, args.output, resolution=args.resolution, margin=args.margin,
    ), indent=2))


if __name__ == "__main__":
    main()
