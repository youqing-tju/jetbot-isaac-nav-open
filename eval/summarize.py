# -*- coding: utf-8 -*-
"""Summarise the three-way eval results into the delivery artifacts.

Reads eval/results/<episode>/<method>.json + the recorded CSVs and writes:
  eval/results/summary.csv           -- one row per (episode, method)
  eval/results/SUMMARY.md            -- the delivery comparison tables
  eval/results/figures/<episode>.png -- per-episode three-method trajectory overlays

    python3 eval/summarize.py
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(REPO, 'eval', 'results')
METHODS = ['nav2', 'hybrid', 'e2e']
METHOD_LABEL = {'nav2': 'Rule-based Nav2', 'hybrid': 'Rule-based + RL hybrid', 'e2e': 'Pure RL'}


def collect(results_dir):
    rows = []
    for episode in sorted(os.listdir(results_dir)):
        ep_dir = os.path.join(results_dir, episode)
        if not os.path.isdir(ep_dir):
            continue
        for method in METHODS:
            path = os.path.join(ep_dir, f'{method}.json')
            if not os.path.exists(path):
                continue
            data = json.load(open(path))
            m = data.get('metrics', {})
            rows.append({
                'episode': episode,
                'method': method,
                'success': data.get('success'),
                'reached': m.get('reached'),
                'collision': m.get('collision'),
                'path_length_m': m.get('path_length_m'),
                'sim_seconds': m.get('sim_seconds'),
                'smoothness': m.get('smoothness_mean_abs_dw'),
                'min_dist_to_goal': m.get('min_dist_to_goal'),
                'min_scan': m.get('min_scan'),
                'leg_exit_code': data.get('leg_exit_code'),
            })
    return rows


def write_csv(rows, path):
    if not rows:
        return
    with open(path, 'w', newline='', encoding='utf-8') as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def fmt(v, pct=False):
    if v is None:
        return '-'
    if pct:
        return f'{float(v):.0%}'
    return f'{v}'


def write_markdown(rows, agg, path):
    lines = ['# Comparison results for three navigation methods', '',
             'Evaluation protocol: 12 fixed episodes (4 long diagonal / 4 shelf aisles / 4 obstacle detours),',
             'with all three methods running the same episodes in the same Isaac Sim pipeline;',
             'world-frame CSV determines trajectory and collision (record_trajectory.py + metrics.py).', '']
    lines.append('## Overall metrics')
    lines.append('')
    lines.append('| Method | Success rate | Collision rate | Mean path length (m) | Mean sim duration (s) | Smoothness mean abs dw |')
    lines.append('|---|---|---|---|---|---|')
    for method in METHODS:
        a = agg.get(method)
        if not a:
            continue
        lines.append(f"| {METHOD_LABEL[method]} | {fmt(a['success_rate'], True)} | "
                     f"{fmt(a['collision_rate'], True)} | "
                     f"{fmt(a['mean_path_length_m'])} | {fmt(a['mean_sim_seconds'])} | "
                     f"{fmt(a['mean_smoothness'])} |")
    lines.append('')
    lines.append('## Per-episode details')
    lines.append('')
    lines.append('| episode | Method | Success | Collision | Path length (m) | Sim duration (s) | min_scan (m) |')
    lines.append('|---|---|---|---|---|---|---|')
    for r in rows:
        lines.append(f"| {r['episode']} | {r['method']} | {fmt(r['success'])} | "
                     f"{fmt(r['collision'])} | {fmt(r['path_length_m'])} | "
                     f"{fmt(r['sim_seconds'])} | {fmt(r['min_scan'])} |")
    lines.append('')
    with open(path, 'w', encoding='utf-8') as fh:
        fh.write('\n'.join(lines))


def reshape_for_aggregate(rows):
    out = []
    for r in rows:
        out.append({
            'method': r['method'],
            'success': r['success'],
            'metrics': {
                'collision': r['collision'],
                'path_length_m': r['path_length_m'],
                'sim_seconds': r['sim_seconds'],
                'smoothness_mean_abs_dw': r['smoothness'],
            },
        })
    return out


def make_figures(results_dir):
    from eval.plot_trajectory import episode_boxes, plot
    fig_dir = os.path.join(results_dir, 'figures')
    os.makedirs(fig_dir, exist_ok=True)
    made = []
    for episode in sorted(os.listdir(results_dir)):
        ep_dir = os.path.join(results_dir, episode)
        if not os.path.isdir(ep_dir):
            continue
        specs = []
        for method in METHODS:
            csv_path = os.path.join(ep_dir, f'{method}.csv')
            if os.path.exists(csv_path):
                specs.append((csv_path, method))
        if not specs:
            continue
        try:
            boxes = episode_boxes(episode)
        except SystemExit:
            boxes = []
        out = os.path.join(fig_dir, f'{episode}.png')
        plot(specs, out, boxes=boxes)
        made.append(out)
    return made


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--results', default=RESULTS)
    ap.add_argument('--no-figures', action='store_true')
    args = ap.parse_args()
    rows = collect(args.results)
    if not rows:
        print('no results found under', args.results)
        return 1
    from eval.metrics import aggregate
    agg = aggregate(reshape_for_aggregate(rows))
    csv_path = os.path.join(args.results, 'summary.csv')
    md_path = os.path.join(args.results, 'SUMMARY.md')
    write_csv(rows, csv_path)
    write_markdown(rows, agg, md_path)
    print(f'summary: {csv_path}\nmarkdown: {md_path}')
    if not args.no_figures:
        made = make_figures(args.results)
        print(f'figures: {len(made)} -> {os.path.join(args.results, "figures")}')
    print(json.dumps(agg, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
