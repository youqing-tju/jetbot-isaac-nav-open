"""Reuse the C1 composer for synchronized Office evaluation recordings."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess

from PIL import Image, ImageDraw

from compose_c1_demo import FPS, SCENE, SIZE, base_layout, render_views, text


CAPTURE_FPS = 10
LEAD_FRAMES = round(0.6 * FPS)
TAIL_FRAMES = FPS
LIVE_CROP = (560, 420, 200, 64)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def read_rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def sha256(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


class VideoInput:
    def __init__(self, path, crop=None):
        probe = json.loads(subprocess.check_output([
            "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
            "stream=width,height,nb_frames,avg_frame_rate", "-of", "json", str(path),
        ]))
        stream, = probe["streams"]
        if stream["avg_frame_rate"] != f"{CAPTURE_FPS}/1":
            raise ValueError(f"{path} is not a {CAPTURE_FPS} Hz recording")
        self.size = crop[:2] if crop else (stream["width"], stream["height"])
        self.frame_bytes = 3 * math.prod(self.size)
        self.count = int(stream["nb_frames"])
        self.command = ["ffmpeg", "-nostdin", "-v", "error", "-threads", "2", "-i", str(path), "-an"]
        if crop:
            self.command.extend(["-filter_threads", "1", "-vf", "crop=" + ":".join(map(str, crop))])
        self.command.extend(["-f", "rawvideo", "-pix_fmt", "rgb24", "-"])

    def __enter__(self):
        self.process = subprocess.Popen(self.command, stdout=subprocess.PIPE)
        return self

    def __exit__(self, error, *_):
        self.process.stdout.close()
        if self.process.wait() and error is None:
            raise RuntimeError("FFmpeg could not decode a camera stream")

    def image(self):
        payload = self.process.stdout.read(self.frame_bytes)
        if len(payload) != self.frame_bytes:
            raise ValueError("Missing a view at the recorded simulation step")
        return Image.frombytes("RGB", self.size, payload)


def phase_at(row, task, complete):
    travelling = "#235673", "#dfeaf1"
    obstacle = "#78521d", "#f3e7d3"
    if row["simulation_s"] == 0.0:
        return "Start ready", *travelling
    if complete:
        return ("Collision stop", "#973e2a", "#f4ded4") if row["collision"] else ("Task complete", "#08594e", "#cfece2")
    if row["hold_s"] > 0:
        return "Hold stop", "#08594e", "#d8eee7"
    if row["position_error_m"] < 0.18:
        return "Align and slow", "#145568", "#e0eef1"
    gates = row["gate_pass_s"]
    if "cart" not in gates and math.dist(task["cart"]["block_xy"], row["xy"]) < 1.55:
        if sum(row["commanded_wheel_rad_s"]) < -.5:
            return "Reverse to yield", *obstacle
        return "Yield to cart", *obstacle
    if "cart" in gates and "box" not in gates and row["box_clearance_m"] < .75:
        return "Avoid low box", *obstacle
    return "Driving to goal", *travelling


def overlay_contact(overview, corners):
    if len(corners) != 8 or any(point is None for point in corners):
        raise ValueError("The contact frame is missing its collision-box projection")
    width, height = overview.size
    points = [(x * width, y * height) for x, y in corners]
    overlay = Image.new("RGBA", overview.size)
    draw = ImageDraw.Draw(overlay)
    floor, top = (0, 2, 6, 4), (1, 3, 7, 5)
    draw.polygon([points[i] for i in floor], fill=(255, 151, 70, 48))
    for plane in (floor, top):
        edges = [points[i] for i in (*plane, plane[0])]
        draw.line(edges, fill="#4e2b21", width=6, joint="curve")
        draw.line(edges, fill="#ffab55", width=3, joint="curve")
    for i in floor:
        draw.line([points[i], points[i + 1]], fill="#ffab55", width=3)
    tip_x, tip_y = max((points[i] for i in top), key=lambda point: point[0])
    label_x = min(width - 150, max(6, tip_x + 14))
    label_y = min(height - 40, max(6, tip_y - 26))
    draw.line((tip_x, tip_y, label_x, label_y + 15), fill="#ffe1b5", width=3)
    draw.rounded_rectangle((label_x, label_y, label_x + 144, label_y + 32), 6, fill="#713c24")
    text(draw, (label_x + 72, label_y + 16), "Desk collider", 19, color="#ffffff", bold=True, anchor="mm")
    return Image.alpha_composite(overview.convert("RGBA"), overlay).convert("RGB")


def projected_marker(point):
    if point is None:
        return None
    x0, y0, x1, y1 = SCENE
    x, y = x0 + (x1 - x0) * point[0], y0 + (y1 - y0) * point[1]
    if x0 + 112 <= x <= x1 - 124 and y0 + 45 <= y <= y1 - 9:
        return x, y
    return None


def load_capture(args):
    recorded = read_json(args.result)
    replay = read_json(args.views / "result.json")
    case, = recorded["episodes"]
    task, = read_json(args.suite)["tasks"]
    trace = read_rows(args.trace)
    projections = read_rows(args.views / replay["recording"]["projections"])
    if not trace or trace[-1] != case["terminal"] or replay["episodes"] != recorded["episodes"]:
        raise ValueError("The camera replay and trajectory do not match the run report")
    if task["id"] != case["task_id"] or sha256(args.suite) != recorded["suite_sha256"]:
        raise ValueError("The task sheet does not match the run report")
    for key in ("suite_sha256", "scene_sha256", "checkpoint_sha256"):
        if replay[key] != recorded[key]:
            raise ValueError(f"The replay uses a different {key}")
    if args.live_overview and args.live_overview.resolve() != (args.result.parent / recorded["recording"]["file"]).resolve():
        raise ValueError("Use the original run report's overview recording")
    initial = {
        **trace[0],
        "simulation_s": 0.0,
        "xy": case["start_xy"],
        "linear_mps": None,
        "angular_rad_s": None,
        "position_error_m": math.dist(case["start_xy"], task["goal_xy"]),
        "yaw_error_deg": math.remainder(task["start_yaw_deg"] - task["goal_yaw_deg"], 360.0),
    }
    samples = [initial, *trace]
    if len(projections) != len(samples) or len(samples) != replay["recording"]["frames"]:
        raise ValueError("The replay lost camera steps")
    for i, (view, row) in enumerate(zip(projections, samples, strict=True)):
        if view["frame"] != i or any(
            not math.isclose(t, i / CAPTURE_FPS, abs_tol=1e-5)
            for t in (view["simulation_s"], row["simulation_s"])
        ):
            raise ValueError(f"The replay is out of sync at frame {i}")
    if args.live_overview and case["terminal"]["collision"]:
        raise ValueError("A terminal contact requires the projected replay overview")
    return case, task, samples, projections, replay


def compose(args):
    case, task, samples, projections, replay = load_capture(args)
    overview_path = args.live_overview or args.views / replay["recording"]["overview"]
    onboard_path = args.views / replay["recording"]["onboard"]
    overview_input = VideoInput(overview_path, LIVE_CROP if args.live_overview else None)
    onboard_input = VideoInput(onboard_path)
    if len(samples) != overview_input.count or len(samples) != onboard_input.count:
        raise ValueError("The source videos do not contain one frame per recorded pose")
    if args.out.exists():
        raise FileExistsError(args.out)
    temporary = args.out.with_suffix(".encoding.mp4")
    encoder = [
        "ffmpeg", "-nostdin", "-v", "error", "-n", "-f", "rawvideo", "-pixel_format", "rgb24",
        "-video_size", f"{SIZE[0]}x{SIZE[1]}", "-framerate", str(FPS), "-i", "-", "-an", "-c:v",
        "libx264", "-threads", "4", "-preset", "fast", "-crf", "17", "-pix_fmt", "yuv420p",
        "-movflags", "+faststart", str(temporary),
    ]
    base = base_layout(args.case_name, title=args.title, note="Recorded trajectory playback  /  Simulation 1×")
    duration = samples[-1]["simulation_s"]
    total_frames = 0
    with overview_input as left, onboard_input as right, subprocess.Popen(encoder, stdin=subprocess.PIPE) as video:
        try:
            for i, (row, view) in enumerate(zip(samples, projections, strict=True)):
                overview, onboard = left.image(), right.image()
                last = i == len(samples) - 1
                contact = last and row["collision"]
                if contact:
                    overview = overlay_contact(overview, view["contact_box"])
                markers = None if args.live_overview else (
                    projected_marker(view["start_xy"]), projected_marker(view["goal_xy"]),
                )
                frame = render_views(
                    base, overview, onboard, row, row["simulation_s"], duration, markers,
                    badge=phase_at(row, task, last), footer="Orange outline marks desk collision box" if contact else None,
                )
                if i == 0:
                    frame.save(args.out.with_name(args.out.stem + "-start.jpg"), quality=94)
                if last:
                    frame.save(args.out.with_name(args.out.stem + "-end.png"))
                repeats = FPS // CAPTURE_FPS + (LEAD_FRAMES if i == 0 else 0) + (TAIL_FRAMES if last else 0)
                packet = frame.tobytes()
                for _ in range(repeats):
                    video.stdin.write(packet)
                total_frames += repeats
                if i % (15 * CAPTURE_FPS) == 0:
                    print(f"Composed simulation time {row['simulation_s']:.1f} / {duration:.1f} s", flush=True)
        finally:
            video.stdin.close()
        if video.wait():
            raise RuntimeError("FFmpeg could not encode the combined video")
    temporary.replace(args.out)
    report = {
        "task": case["task_id"], "outcome": case["outcome"], "simulation_s": duration, "native_samples": len(samples),
        "intro_s": LEAD_FRAMES / FPS, "final_hold_s": TAIL_FRAMES / FPS, "video_frames": total_frames,
        "video_fps": FPS, "video_resolution": SIZE, "scene_sha256": replay["scene_sha256"],
        "checkpoint_sha256": replay["checkpoint_sha256"], "trace_sha256": sha256(args.trace),
        "overview_source": "live" if args.live_overview else "pose_replay",
        "overview_sha256": sha256(overview_path), "onboard_sha256": sha256(onboard_path),
        "video_sha256": sha256(args.out),
    }
    args.out.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("views", "result", "trace", "suite", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--live-overview", type=Path, help="Use the matching run's original overview")
    parser.add_argument("--title", required=True)
    parser.add_argument("--case-name", required=True)
    compose(parser.parse_args())


if __name__ == "__main__":
    main()
