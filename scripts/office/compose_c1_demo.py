"""Build a continuous 1x Office task film from the live simulation frames."""
from __future__ import annotations

import bisect
import csv
import hashlib
import json
import math
import os
import subprocess
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

FPS = 30
SIZE = (1920, 1080)
SCENE = (40, 124, 1256, 1036)
ONBOARD = (1321, 173, 1857, 575)
COLOR_BG = "#edf2f5"
COLOR_INK = "#162b3b"
COLOR_MUTED = "#455e72"
COLOR_TEAL = "#0b695d"
COLOR_LINE = "#d3dfe6"
FONT_BASE = Path("/usr/share/fonts/opentype/noto")
FONTS = {}


def font(size, bold=False):
    key = (size, bold)
    if key not in FONTS:
        name = "NotoSansCJK-Bold.ttc" if bold else "NotoSansCJK-Regular.ttc"
        if sys.platform == "win32":
            base = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"
            name = "Noto Sans SC Bold (TrueType).otf" if bold else "Noto Sans SC (TrueType).otf"
            FONTS[key] = ImageFont.truetype(str(base / name), size=size)
        else:
            FONTS[key] = ImageFont.truetype(str(FONT_BASE / name), size=size, index=2)
    return FONTS[key]


def text(draw, point, label, size, *, color=COLOR_INK, bold=False, anchor=None):
    draw.text(point, label, fill=color, font=font(size, bold), anchor=anchor)


def cross(a, b):
    return tuple(a[(i + 1) % 3] * b[(i + 2) % 3] - a[(i + 2) % 3] * b[(i + 1) % 3] for i in range(3))


def unit(v):
    mag = math.sqrt(sum(x*x for x in v))
    return tuple(x / mag for x in v)


def dot(a, b):
    return sum(x*y for x, y in zip(a, b, strict=True))


def projected_floor_markers(result):
    start, goal = result["start_xy"], result["goal_xy"]
    cx, cy = ((a + b) * 0.5 for a, b in zip(start, goal, strict=True))
    eye = (cx + 0.16, cy - 0.82, 2.18)
    target = (cx + 0.08, cy + 0.02, 0.035)
    forward = unit(tuple(a - b for a, b in zip(target, eye, strict=True)))
    right = unit(cross(forward, (0, 0, 1)))
    up = cross(right, forward)

    def pixel(point):
        delta = (point[0] - eye[0], point[1] - eye[1], 0.008 - eye[2])
        depth = dot(forward, delta)
        x = 0.5 + 16.7 * dot(right, delta) / (22 * depth)
        y = 0.5 - 16.7 * dot(up, delta) / (16.5 * depth)
        x0, y0, x1, y1 = SCENE
        return x0 + x * (x1 - x0), y0 + y * (y1 - y0)

    return pixel(start), pixel(goal)


def open_resize(source, region):
    x0, y0, x1, y1 = region
    size = (x1 - x0, y1 - y0)
    if isinstance(source, Image.Image):
        return source.resize(size, Image.Resampling.LANCZOS)
    with Image.open(source) as raster:
        return raster.convert("RGB").resize(size, Image.Resampling.LANCZOS)


def marker(draw, xy, label, color, *, is_goal=False):
    x, y = xy
    # Label beside the floor point so the telemetry never covers the robot.
    dx = 46 if is_goal else -110
    bx, by = x + dx, y - 41
    draw.line((x, y, bx + (0 if is_goal else 72), by + 17), fill="#f5fafb", width=3)
    draw.ellipse((x - 6, y - 6, x + 6, y + 6), fill=color, outline="#f5fafb", width=2)
    draw.rounded_rectangle((bx, by, bx + 72, by + 36), 7, fill=color)
    text(draw, (bx + 36, by + 18), label, 19, color="#ffffff", bold=True, anchor="mm")


def stable_phase(row, box_y, video_t, run_end):
    if video_t < 0:
        return "Start ready", "#235673", "#dfeaf1"
    if video_t >= run_end - 1e-6:
        return "Task complete", "#08594e", "#cfece2"
    if row["hold_s"] > 0:
        return "Hold stop", "#08594e", "#d8eee7"
    if row["position_error_m"] < 0.18:
        return "Align and slow", "#145568", "#e0eef1"
    cart = row["cart"]
    if cart["active"] and cart["physics_xy"] is not None:
        if cart["state"] == "stop":
            return "Cart blocks aisle", "#78521d", "#f3e7d3"
        if abs(cart["physics_xy"][0] - 1.11) < 1.3:
            return "Cart departing", "#78521d", "#f3e7d3"
    if box_y - 0.55 < row["xy"][1] < box_y + 0.28:
        return "Avoid low box", "#78521d", "#f3e7d3"
    return "Driving to goal", "#235673", "#dfeaf1"


def base_layout(task_id, *, title="Office C1 complete task demo", note="Moving cart + low box  /  Simulation 1×"):
    frame = Image.new("RGB", SIZE, COLOR_BG)
    draw = ImageDraw.Draw(frame)
    draw.rectangle((0, 0, 1920, 8), fill="#116c64")
    text(draw, (40, 25), title, 42, bold=True)
    text(draw, (42, 83), "JetBot  ·  LiDAR + depth  ·  PPO wheel control", 22, color=COLOR_MUTED)
    text(draw, (1874, 34), task_id, 26, bold=True, anchor="ra")
    text(draw, (1874, 77), note, 21, color=COLOR_MUTED, anchor="ra")
    draw.rounded_rectangle((1296, 124, 1881, 599), radius=9, fill="#ffffff", outline=COLOR_LINE, width=2)
    text(draw, (1321, 133), "Onboard RGB view", 24, bold=True)
    draw.rounded_rectangle((1296, 620, 1881, 1036), radius=9, fill="#ffffff", outline=COLOR_LINE, width=2)
    return frame


def render_frame(base, take, source, row, task_t, duration, box_y, marker_xy):
    return render_views(
        base, take / "frames" / source["scene_jpg"], take / "frames" / source["onboard_jpg"],
        row, task_t, duration, marker_xy, badge=stable_phase(row, box_y, task_t, duration),
    )


def render_views(base, overview, onboard, row, task_t, duration, marker_xy=None, *, badge, footer=None):
    """Use the original C1 layout with two already synchronized views."""
    frame = base.copy()
    frame.paste(open_resize(overview, SCENE), SCENE[:2])
    frame.paste(open_resize(onboard, ONBOARD), ONBOARD[:2])
    draw = ImageDraw.Draw(frame)
    if marker_xy is not None:
        start, goal = marker_xy
        if start is not None:
            marker(draw, start, "Start", "#29495e")
        if goal is not None:
            marker(draw, goal, "Goal", "#116c64", is_goal=True)

    phase, color, fill = badge
    draw.rounded_rectangle((1321, 645, 1558, 692), 8, fill=fill)
    text(draw, (1336, 654), phase, 23, color=color, bold=True)
    sim_time = min(duration, max(0, task_t))
    text(draw, (1857, 669), f"{sim_time:05.2f} s", 28, color=COLOR_INK, bold=True, anchor="rm")
    draw.rounded_rectangle((1321, 709, 1857, 716), 3, fill="#e1e9ed")
    progress = round(536 * sim_time / duration)
    if progress > 0:
        draw.rounded_rectangle((1321, 709, 1321 + progress, 716), 3, fill="#23857a")

    linear, angular = row["linear_mps"], row["angular_rad_s"]
    metrics = (
        ("Position error", f"{100 * row['position_error_m']:.2f} cm"),
        ("Heading error", f"{abs(row['yaw_error_deg']):.2f}°"),
        ("Planar speed", f"{linear:.3f} m/s" if linear is not None else "–"),
        ("Angular speed", f"{angular:.3f} rad/s" if angular is not None else "–"),
    )
    for i, (label, value) in enumerate(metrics):
        x, y = 1321 + (i % 2) * 274, 751 + (i // 2) * 92
        text(draw, (x, y), label, 20, color=COLOR_MUTED)
        text(draw, (x, y + 29), value, 31, bold=True)
    draw.line((1321, 933, 1857, 933), fill=COLOR_LINE, width=2)
    if footer is None:
        hold = min(0.5, row["hold_s"])
        text(draw, (1321, 962), "Stop hold", 21, color=COLOR_MUTED)
        text(draw, (1857, 961), f"{hold:.2f} / 0.50 s", 27, color=COLOR_TEAL, bold=True, anchor="ra")
    else:
        text(draw, (1321, 962), footer, 21, color=color)
    return frame


def main():
    case, output = Path(sys.argv[1]), Path(sys.argv[2])
    preview = len(sys.argv) > 3 and sys.argv[3] == "--preview"
    show_markers = "--no-markers" not in sys.argv[3:]
    take = case / "recording"
    capture = json.loads((take / "capture.json").read_text())
    result = json.loads((case / "result.json").read_text())
    rows = list(csv.DictReader((take / "frames.csv").open(encoding="utf-8")))
    trace = [json.loads(line) for line in (case / "trace.jsonl").read_text().splitlines()]
    assert capture["outcome"] == result["outcome"] == "success" and capture["capture_error"] is None
    assert trace[-1] == result["terminal"] and result["final_wheel_targets_rad_s"] == [0.0, 0.0]
    assert len(rows) == capture["captured_frames"]
    frame_times = [float(row["physics_s"]) for row in rows]
    sim_times = [row["sim_s"] for row in trace]
    start_s, duration = capture["physics_task_start_s"], sim_times[-1]
    assert abs(capture["physics_task_end_s"] - start_s - duration) < 1e-6
    assert not any(row["contacts"] for row in trace)
    assert all(row["command_rad_s"] == row["policy_target_rad_s"] for row in trace[:-1])
    assert trace[-1]["hold_s"] >= 0.5
    gaps = [b-a for a, b in zip(frame_times, frame_times[1:])]
    assert max(gaps) <= 0.1001, max(gaps)

    pre_ticks = min(round(0.60 * FPS), int((start_s - frame_times[0]) * FPS))
    end_ticks = int((frame_times[-1] - start_s) * FPS)
    assert pre_ticks >= 12 and end_ticks >= (duration + 0.90) * FPS
    end_ticks = min(end_ticks, math.floor((duration + 1.12) * FPS))
    box_y = result["obstacle"]["center"][1]
    marker_xy = projected_floor_markers(result) if show_markers else None
    base = base_layout(result["task_id"])

    def choose(k):
        task_t = k / FPS
        goal_time = start_s + task_t
        index = bisect.bisect_left(frame_times, goal_time)
        near = min(range(max(0, index-1), min(len(rows), index+1)), key=lambda m: abs(frame_times[m] - goal_time))
        trace_index = max(0, bisect.bisect_right(sim_times, task_t + 1e-6) - 1)
        image = render_frame(base, take, rows[near], trace[trace_index], task_t, duration, box_y, marker_xy)
        return image, near, trace_index

    if preview:
        output.mkdir(parents=True, exist_ok=True)
        for label, k in (("start", -10), ("box", int(duration * FPS * 0.46)),
                         ("goal", round(duration * FPS) + 12)):
            frame, _, _ = choose(k)
            frame.save(output / f"{label}.jpg", quality=94)
        print("FUSION_DEMO_PREVIEW", output)
        return

    temp = output.with_suffix(".encoding.mp4")
    use = []
    process = subprocess.Popen(
        ["ffmpeg", "-y", "-hide_banner", "-loglevel", "warning", "-f", "rawvideo", "-pix_fmt",
         "rgb24", "-s:v", f"{SIZE[0]}x{SIZE[1]}", "-r", str(FPS), "-i", "pipe:0", "-an", "-c:v",
         "libx264", "-threads", "6", "-preset", "fast", "-crf", "17", "-pix_fmt", "yuv420p",
         "-movflags", "+faststart", str(temp)], stdin=subprocess.PIPE,
    )
    spans = list(range(-pre_ticks, end_ticks + 1))
    try:
        for k in spans:
            frame, near, telemetry = choose(k)
            process.stdin.write(frame.tobytes())
            use.append((k, near, telemetry))
    finally:
        process.stdin.close()
        status = process.wait()
    if status != 0 or len(use) != len(spans):
        raise RuntimeError(f"Encoding error {status} after {len(use)} frames")
    temp.replace(output)
    report = {
        "task_id": result["task_id"], "outcome": result["outcome"], "weight_sha256": result["weight_sha256"],
        "task_simulation_s": duration, "native_capture_frames": len(rows), "max_source_frame_gap_s": max(gaps),
        "encoded_frames": len(use), "unique_source_frames_used": len({n for _, n, _ in use}),
        "max_source_time_offset_s": max(abs(frame_times[n] - start_s - k/FPS) for k, n, _ in use),
        "first_frame_relative_s": use[0][0] / FPS, "last_frame_relative_s": use[-1][0] / FPS,
        "playback_fps": FPS, "resolution": SIZE, "video_file": output.name,
        "video_sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
    }
    output.with_suffix(".json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("FUSION_DEMO_ENCODED", json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
