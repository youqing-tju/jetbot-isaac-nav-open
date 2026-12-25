#!/usr/bin/env python3
"""Automatically check demo assets (five checks from the original specification, section 2.6).

    python3 eval/check_demo_assets.py
"""
from __future__ import annotations

import glob
import json
import os
import subprocess

import numpy as np
from PIL import Image

REPO = '/home/admin/jetbot-isaac-nav'
RES = os.path.join(REPO, 'eval', 'results')
# Demo files and their source runs. Raw records for these three runs are in
# eval/results/demo_batch_20261012/ (rerun on 2026-10-12 for demo recording;
# tags match archive_static_v2_20261011/ used for delivery results, but values differ).
DEMO_BATCH = os.path.join(REPO, 'eval', 'results', 'demo_batch_20261012')
EXPECT = {'demo_A_static': 'A_static_r1',
          'demo_B_static': 'B_static_r2',
          'demo_C_static': 'C_static_r1'}


def frames_of(path):
    im = Image.open(path)
    out = []
    try:
        while True:
            out.append(np.asarray(im.convert('RGB')).copy())
            im.seek(im.tell() + 1)
    except EOFError:
        pass
    return out


def main():
    rows = []
    for stem, tag in EXPECT.items():
        gif = os.path.join(RES, f'{stem}.gif')
        mp4 = os.path.join(RES, f'{stem}.mp4')
        summ = os.path.join(DEMO_BATCH, f'isaac_{tag}_summary.json')
        r = {'asset': stem, 'source_tag': tag}
        if not os.path.exists(gif):
            r['error'] = 'gif missing'; rows.append(r); continue
        fr = frames_of(gif)
        bright = [float(f.mean()) for f in fr]
        r['frames'] = len(fr)
        r['size'] = f'{fr[0].shape[1]}x{fr[0].shape[0]}'
        r['gif_mb'] = round(os.path.getsize(gif) / 1e6, 2)
        r['bright_min'] = round(min(bright), 1)
        r['moved_pixel_diff'] = round(float(np.abs(fr[0].astype(int) - fr[-1].astype(int)).mean()), 1)
        r['brightness_ok'] = min(bright) > 10
        r['frames_ok'] = len(fr) >= 50
        r['moved_ok'] = r['moved_pixel_diff'] > 1.0
        r['size_ok'] = r['gif_mb'] <= 10.0
        if os.path.exists(mp4):
            dur = subprocess.run(['ffprobe', '-v', 'error', '-show_entries', 'format=duration',
                                  '-of', 'csv=p=0', mp4], capture_output=True, text=True).stdout.strip()
            wh = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v',
                                 '-show_entries', 'stream=width,height', '-of', 'csv=p=0', mp4],
                                capture_output=True, text=True).stdout.strip()
            r['mp4_duration_s'] = round(float(dur), 2) if dur else None
            r['mp4_res'] = wh
            r['ffprobe_ok'] = bool(dur and wh)
        if os.path.exists(summ):
            d = json.load(open(summ))
            r['end_err_m'] = d['end_err_m']
            r['reached_0.35'] = d.get('reached_0.35')
            r['tol_used'] = d.get('tol_used')
        rows.append(r)

    out = os.path.join(RES, 'demo_selfcheck.json')
    with open(out, 'w') as fh:
        json.dump(rows, fh, indent=2)
    for r in rows:
        ok = all(r.get(k) for k in ('frames_ok', 'brightness_ok', 'moved_ok', 'size_ok', 'ffprobe_ok'))
        print(f"{r['asset']:16s} {r.get('size')} {str(r.get('frames')) + 'frames':>8s} "
              f"{str(r.get('gif_mb')) + 'MB':>9s} min brightness={r.get('bright_min')} "
              f"first/last diff={r.get('moved_pixel_diff')} dur={r.get('mp4_duration_s')}s "
              f"err={r.get('end_err_m')} reached={r.get('reached_0.35')} => {'PASS' if ok else 'CHECK'}")
    print('wrote', out)


if __name__ == '__main__':
    main()
