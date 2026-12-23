#!/usr/bin/env python3
"""Recompute Isaac-run summaries from the saved CSVs (no re-simulation).

Why: the success criterion drifted between three places (0.15 Nav2 goal checker /
0.2 in the old evaluator / 0.35 phase-2 acceptance), so the `reached` field in
older summary files is not comparable.  This tool re-derives every summary from
the trajectory CSV alone and writes both `reached_0.2` and `reached_0.35`
(plus `tol_used`), so the same data always yields the same answer.

    python3 eval/recompute_isaac_summary.py                 # all isaac_*.csv
    python3 eval/recompute_isaac_summary.py --goal 7.2 2.3   # explicit goal
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import math
import os

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(REPO, 'eval', 'results')
TOL_DEFAULT = 0.35


def compute(csv_path, goal, tol):
    with open(csv_path) as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        return None
    gx, gy = goal
    ex, ey = float(rows[-1]['x']), float(rows[-1]['y'])
    end_err = math.hypot(ex - gx, ey - gy)
    t0, t1 = float(rows[0]['t_sim']), float(rows[-1]['t_sim'])

    min_clear = None
    if 'min_clear' in rows[-1]:
        vals = [float(r['min_clear']) for r in rows
                if r.get('min_clear') not in (None, '', 'nan')]
        vals = [v for v in vals if math.isfinite(v) and v < 90.0]
        if vals:
            min_clear = round(min(vals), 3)

    amcl_delta = None
    if 'amcl_x' in rows[-1]:
        last = rows[-1]
        try:
            ax, ay = float(last['amcl_x']), float(last['amcl_y'])
            if math.isfinite(ax) and math.isfinite(ay):
                amcl_delta = round(math.hypot(ax - ex, ay - ey), 3)
        except (ValueError, KeyError):
            pass

    tag = os.path.basename(csv_path)[len('isaac_'):-len('.csv')]
    return {
        'tag': tag,
        'goal_world': [gx, gy],
        'tol_used': tol,
        'reached': bool(end_err < tol),
        'reached_0.35': bool(end_err < 0.35),
        'reached_0.2': bool(end_err < 0.2),
        'end_err_m': round(end_err, 3),
        'end_xy': [round(ex, 3), round(ey, 3)],
        'min_clear_m': min_clear,
        'collision': bool(min_clear is not None and min_clear <= 0.12),
        'sim_seconds': round(t1 - t0, 2),
        'odom_samples': len(rows),
        'amcl_vs_odom_end_m': amcl_delta,
        'recomputed': True,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--goal', nargs=2, type=float, default=[7.2, 2.3],
                    help='goal in world frame (default: the static-batch goal)')
    ap.add_argument('--tol', type=float, default=TOL_DEFAULT)
    ap.add_argument('--pattern', default=os.path.join(RESULTS, 'isaac_*.csv'))
    args = ap.parse_args()

    n = 0
    for path in sorted(glob.glob(args.pattern)):
        s = compute(path, args.goal, args.tol)
        if s is None:
            continue
        out = path.replace('.csv', '_summary.json')
        with open(out, 'w') as fh:
            json.dump(s, fh, indent=2)
        n += 1
        print(f"{s['tag']:22s} err={s['end_err_m']:6.3f}  "
              f"0.2={'Y' if s['reached_0.2'] else 'n'}  "
              f"0.35={'Y' if s['reached_0.35'] else 'n'}  "
              f"clear={s['min_clear_m']}  amcl_delta={s['amcl_vs_odom_end_m']}")
    print(f'recomputed {n} summaries (tol={args.tol})')


if __name__ == '__main__':
    main()
