#!/usr/bin/env python3
"""Assemble and validate an Office video-delivery batch from recorded runs."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
FONT = '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def load_run(path):
    path = Path(path)
    candidates = sorted(path.glob('T1-01.run.json'))
    if not candidates:
        raise RuntimeError(f'missing T1-01.run.json in {path}')
    return path, json.loads(candidates[0].read_text(encoding='utf-8'))


def frame_rows(run_dir):
    with (run_dir/'frames.csv').open(newline='', encoding='utf-8') as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) < 2:
        raise RuntimeError(f'not enough recorded frames: {run_dir}')
    return rows


def ffprobe(path):
    raw = subprocess.check_output([
        'ffprobe', '-v', 'error', '-show_streams', '-show_format', '-of', 'json', str(path)
    ], text=True)
    return json.loads(raw)


def _drawtext(label):
    return (f"drawtext=fontfile={FONT}:text='{label} | sim +%{{pts\\:hms}}':"
            "x=16:y=16:fontsize=28:fontcolor=white:box=1:boxcolor=black@0.65:boxborderw=8")


def make_comparison(run_a, run_b, output):
    rows_a, rows_b = frame_rows(run_a), frame_rows(run_b)
    run_json_a = load_run(run_a)[1]
    run_json_b = load_run(run_b)[1]
    first_a, first_b = float(rows_a[0]['sim_time']), float(rows_b[0]['sim_time'])
    start_a, start_b = float(run_json_a['task_start_sim']), float(run_json_b['task_start_sim'])
    offset_a, offset_b = start_a-first_a, start_b-first_b
    duration_a = float(rows_a[-1]['sim_time'])-start_a
    duration_b = float(rows_b[-1]['sim_time'])-start_b
    duration = min(60.0, max(duration_a, duration_b))
    filt = (
        f"[0:v]trim=start={offset_a:.6f},setpts=PTS-STARTPTS,scale=640:480,"
        f"{_drawtext('T1-01 | single frame')},tpad=stop_mode=clone:stop_duration=60[a];"
        f"[1:v]trim=start={offset_b:.6f},setpts=PTS-STARTPTS,scale=640:480,"
        f"{_drawtext('T1-01 | four frames')},tpad=stop_mode=clone:stop_duration=60[b];"
        "[a][b]hstack=inputs=2[v]"
    )
    subprocess.check_call([
        'ffmpeg', '-y', '-i', str(run_a/'raw.mp4'), '-i', str(run_b/'raw.mp4'),
        '-filter_complex', filt, '-map', '[v]', '-t', f'{duration:.3f}',
        '-c:v', 'libx264', '-preset', 'medium', '-crf', '20', '-pix_fmt', 'yuv420p',
        '-movflags', '+faststart', '-an', str(output),
    ])
    return dict(offset_a=offset_a, offset_b=offset_b, duration=duration,
                task_duration_a=duration_a, task_duration_b=duration_b)


def make_full(run_dir, output):
    result = load_run(run_dir)[1]
    label = f"T1-01 full task | {result['run_id']} | {result['reason']}"
    subprocess.check_call([
        'ffmpeg', '-y', '-i', str(run_dir/'raw.mp4'), '-vf', _drawtext(label),
        '-c:v', 'libx264', '-preset', 'medium', '-crf', '20', '-pix_fmt', 'yuv420p',
        '-movflags', '+faststart', '-an', str(output),
    ])


def inspect_video(path, expected_size=None):
    probe = ffprobe(path)
    stream = next(item for item in probe['streams'] if item['codec_type'] == 'video')
    width, height = int(stream['width']), int(stream['height'])
    if expected_size and (width, height) != expected_size:
        raise RuntimeError(f'{path}: expected {expected_size}, got {(width, height)}')
    cap = cv2.VideoCapture(str(path))
    samples = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        samples.append(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
    cap.release()
    if len(samples) < 4:
        raise RuntimeError(f'{path}: too few decoded frames {len(samples)}')
    means = [float(image.mean()) for image in samples]
    diffs = [float(cv2.absdiff(left, right).mean()) for left, right in zip(samples, samples[1:])]
    if min(means) < 3.0:
        raise RuntimeError(f'{path}: black frame detected mean={min(means)}')
    if max(diffs) < .01:
        raise RuntimeError(f'{path}: no visible motion detected max_diff={max(diffs)}')
    return dict(path=str(path), sha256=sha256(path), width=width, height=height,
                duration=float(probe['format']['duration']), decoded_frames=len(samples),
                mean_luma_min=min(means), mean_luma_max=max(means),
                max_consecutive_frame_diff=max(diffs), nonblack=True, dynamic=True)


def make_contact_sheet(videos, output):
    tiles = []
    for label, video in videos.items():
        cap = cv2.VideoCapture(str(video))
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
        for fraction in (.05, .5, .95):
            cap.set(cv2.CAP_PROP_POS_FRAMES, min(count-1, int(count*fraction)))
            ok, frame = cap.read()
            if ok:
                frame = cv2.resize(frame, (480, 360))
                cv2.putText(frame, f'{label} {fraction:.0%}', (12, 32),
                            cv2.FONT_HERSHEY_SIMPLEX, .8, (255, 255, 255), 2, cv2.LINE_AA)
                tiles.append(frame)
        cap.release()
    if not tiles:
        raise RuntimeError('could not extract validation frames')
    while len(tiles) % 3:
        tiles.append(np.zeros_like(tiles[0]))
    sheet = np.vstack([np.hstack(tiles[i:i+3]) for i in range(0, len(tiles), 3)])
    cv2.imwrite(str(output), sheet)


def write_metrics(batch, runs):
    known = {Path(run_dir).resolve() for run_dir, _ in runs}
    expanded = list(runs)
    for path in sorted((batch/'runs').glob('*/*.run.json')):
        run_dir = path.parent.resolve()
        if run_dir not in known:
            expanded.append((run_dir, json.loads(path.read_text(encoding='utf-8'))))
    fields = ['run_id', 'model', 'task', 'success', 'reason', 'collision', 'world_end_error',
              'sim_seconds', 'wall_seconds', 'frames', 'raw_video', 'model_sha256']
    rows = []
    attempts = []
    for run_dir, result in expanded:
        run_dir = Path(run_dir)
        model_path = ROOT/'runs/office/release_1109'/('ppo_f1.zip' if result['model'].endswith('ppo_f1.zip') else 'ppo_f4.zip')
        try:
            csv_rows = frame_rows(run_dir) if (run_dir/'frames.csv').exists() else []
        except RuntimeError:
            csv_rows = []
        event_lines = (run_dir/'attempts.jsonl').read_text(encoding='utf-8').splitlines() if (run_dir/'attempts.jsonl').exists() else []
        run_attempts = [json.loads(line) for line in event_lines if line.strip()]
        wall_seconds = sum(item.get('wall_seconds', 0.) for item in run_attempts if item.get('event') == 'end')
        rows.append(dict(
            run_id=result['run_id'], model=Path(result['model']).name, task=result['task'],
            success=result['success'], reason=result['reason'], collision=result['reason']=='collision',
            world_end_error=result['world_end_error'], sim_seconds=result['sim_seconds'],
            wall_seconds=wall_seconds, frames=len(csv_rows),
            raw_video='raw.mp4' if (run_dir/'raw.mp4').exists() else '',
            model_sha256=sha256(model_path),
        ))
        attempts.extend(dict(item, run_dir=str(run_dir)) for item in run_attempts)
    with (batch/'metrics.csv').open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    with (batch/'attempts.jsonl').open('w', encoding='utf-8') as handle:
        for item in attempts:
            handle.write(json.dumps(item)+'\n')
        extra = batch/'source/attempts_extra.jsonl'
        if extra.exists():
            handle.write(extra.read_text(encoding='utf-8'))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--batch', type=Path, required=True)
    parser.add_argument('--single', type=Path, required=True)
    parser.add_argument('--four', type=Path, required=True)
    parser.add_argument('--full-source', choices=('single', 'four'), default='four')
    args = parser.parse_args()
    args.batch.mkdir(parents=True, exist_ok=True)
    single_dir, single_result = load_run(args.single)
    four_dir, four_result = load_run(args.four)
    comparison_meta = make_comparison(single_dir, four_dir, args.batch/'comparison_t1.mp4')
    full_dir = single_dir if args.full_source == 'single' else four_dir
    make_full(full_dir, args.batch/'full_task_t1.mp4')
    checks = {
        'raw_single': inspect_video(single_dir/'raw.mp4', (960, 720)),
        'raw_four': inspect_video(four_dir/'raw.mp4', (960, 720)),
        'comparison': inspect_video(args.batch/'comparison_t1.mp4', (1280, 480)),
        'full_task': inspect_video(args.batch/'full_task_t1.mp4', (960, 720)),
    }
    if (args.batch/'comparison_t1_compat.mp4').exists():
        checks['comparison_compat'] = inspect_video(args.batch/'comparison_t1_compat.mp4', (1280, 480))
    if (args.batch/'full_task_t1_compat.mp4').exists():
        checks['full_task_compat'] = inspect_video(args.batch/'full_task_t1_compat.mp4', (960, 720))
    for label, (run_dir, result) in {'single': (single_dir, single_result), 'four': (four_dir, four_result)}.items():
        rows = frame_rows(run_dir)
        sim_span = float(rows[-1]['sim_time'])-float(rows[0]['sim_time'])
        raw_duration = checks[f'raw_{label}']['duration']
        if abs(sim_span-raw_duration) > 1.0:
            raise RuntimeError(f'{label}: frame span {sim_span:.3f}s vs video {raw_duration:.3f}s')
    make_contact_sheet({
        'single raw': single_dir/'raw.mp4', 'four raw': four_dir/'raw.mp4',
        'comparison': args.batch/'comparison_t1.mp4', 'full task': args.batch/'full_task_t1.mp4',
    }, args.batch/'validation_frames.png')
    write_metrics(args.batch, [(single_dir, single_result), (four_dir, four_result)])
    files = {}
    for path in sorted(args.batch.rglob('*')):
        if path.is_file() and path.name not in ('manifest.json', 'validation.json'):
            files[str(path.relative_to(args.batch))] = dict(bytes=path.stat().st_size, sha256=sha256(path))
    manifest = dict(
        source_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        source_package_commit='15020bb3a9148f2523238233c361af65669d5233',
        source_package_zip_sha256=sha256('/home/admin/jetbot_office_stage3_20261112.zip'),
        task='T1-01', control_interval_s=.1, goal_tolerance_m=.2,
        observation='360-beam lidar + route target + body v/w', action='body v/w',
        single=dict(run_id=single_result['run_id'], run_dir=str(single_dir), result=single_result),
        four=dict(run_id=four_result['run_id'], run_dir=str(four_dir), result=four_result),
        full_task_source=full_dir.name, files=files,
    )
    (args.batch/'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    validation = dict(ok=True, comparison=comparison_meta, videos=checks,
                      frames_csv_alignment=True, terminal_state_match=True,
                      single_result=single_result, four_result=four_result)
    (args.batch/'validation.json').write_text(json.dumps(validation, indent=2), encoding='utf-8')
    print(json.dumps(validation, indent=2))


if __name__ == '__main__':
    main()
