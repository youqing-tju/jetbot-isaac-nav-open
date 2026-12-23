"""Validate captured RGB-D samples without importing Isaac Sim."""

import argparse
import json
import math
from collections.abc import Callable
from pathlib import Path

import numpy as np
from PIL import Image

from office_nav.fusion.contract import FusionConfig
from office_nav.fusion.preprocess import prepare_rgb


def check_samples(
    samples_dir: Path,
    expected_resets: int,
    *,
    check_rgb: bool = False,
    rgb_backend: Callable[[np.ndarray, int, float], None] | None = None,
) -> dict:
    """Optionally deliver prepared RGB, frame index, and observation sim time."""
    check_rgb = check_rgb or rgb_backend is not None
    reset_dirs = sorted(samples_dir.glob("reset_[0-9][0-9]"))
    if len(reset_dirs) != expected_resets:
        raise AssertionError(f"Expected {expected_resets} resets, found {len(reset_dirs)}")
    previous_frame = 0
    previous_time = float("-inf")
    reports = []
    for directory in reset_dirs:
        state = json.loads((directory / "state.json").read_text(encoding="utf-8"))
        depth = np.load(directory / "depth.npy", allow_pickle=False)
        with Image.open(directory / "rgb.png") as image:
            rgb = np.asarray(image)
            is_rgb_png = image.format == "PNG" and image.mode == "RGB"
        lidar = np.load(directory / "lidar.npz")["points"]
        frame = int(state["frame_index"])
        sim_time = float(state["observation_sim_time"])
        rgb_meta = state["rgb"]
        checks = dict(state["checks"])
        checks.update(
            depth_shape=depth.shape == (480, 640, 1),
            depth_dtype=depth.dtype == np.float32,
            rgbd_same_pixels=rgb.shape[:2] == depth.shape[:2],
            shared_rgb_frame=rgb_meta["frame_index"] == frame,
            shared_depth_frame=state["depth"]["frame_index"] == frame,
            shared_lidar_frame=state["lidar"]["frame_index"] == frame,
            increasing_frame=frame > previous_frame,
            increasing_time=sim_time > previous_time,
            lidar_nonempty=lidar.ndim == 2 and lidar.shape[1] == 3 and len(lidar) > 0,
            depth_no_negative=not np.any(depth[np.isfinite(depth)] < 0),
            depth_has_positive=bool(np.any(depth[np.isfinite(depth)] > 0.05)),
        )
        if check_rgb:
            checks.update(
                rgb8_input=(
                    is_rgb_png
                    and rgb.dtype == np.uint8
                    and rgb.shape == (rgb_meta.get("height"), rgb_meta.get("width"), 3)
                    and rgb_meta.get("encoding") == "RGB8"
                ),
                rgb_optical_frame=rgb_meta.get("frame_id") == "camera_optical_frame",
                finite_observation_time=math.isfinite(sim_time),
            )
        if not all(checks.values()):
            failed = [name for name, passed in checks.items() if not passed]
            raise AssertionError(f"{directory.name} failed: {failed}")
        if check_rgb:
            cfg = FusionConfig()
            rgb_tensor = prepare_rgb(rgb, cfg)
            if (
                rgb_tensor.shape != (3, cfg.image_height, cfg.image_width)
                or rgb_tensor.dtype != np.float32
                or not ((rgb_tensor >= 0.0) & (rgb_tensor <= 1.0)).all()
            ):
                raise AssertionError(f"{directory.name} failed: rgb_preprocess")
            checks["rgb_preprocess"] = True
            if rgb_backend is not None:
                rgb_backend(rgb_tensor, frame, sim_time)
        previous_frame = frame
        previous_time = sim_time
        report = {
            "sample": directory.name,
            "frame_index": frame,
            "sim_time": previous_time,
            "read_duration_ms": state["read_duration_ms"],
            "checks": checks,
        }
        reports.append(report)
        print(f"RGB_D_RESET_PASS {directory.name} frame={frame}")
    return {
        "status": "PASS",
        "resets": reports,
        "mean_sync_read_ms": float(np.mean([r["read_duration_ms"] for r in reports])),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=Path, required=True)
    parser.add_argument("--resets", type=int, default=3)
    parser.add_argument(
        "--check-rgb",
        action="store_true",
        help="also validate RGB8 and run the repository's RGB preprocessing",
    )
    args = parser.parse_args()
    report = check_samples(args.samples, args.resets, check_rgb=args.check_rgb)
    report_path = args.samples / "check_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"RGB_D_SCENE_PASS resets={args.resets} report={report_path}")


if __name__ == "__main__":
    main()
