# -*- coding: utf-8 -*-
"""Local tests for metrics + summarize on synthetic results."""
import csv
import json

from eval.metrics import aggregate, compute_episode_metrics
from eval.summarize import collect, reshape_for_aggregate


def _csv(path, pts, min_scan=0.8):
    with open(path, 'w', newline='', encoding='utf-8') as fh:
        w = csv.writer(fh)
        w.writerow(['t_sim', 'x', 'y', 'yaw', 'v', 'w', 'min_scan'])
        t = 0.0
        for x, y in pts:
            w.writerow([f'{t:.1f}', x, y, 0.0, 0.25, 0.1, min_scan])
            t += 0.1


def test_metrics_success_and_collision(tmp_path):
    ok = str(tmp_path / 'ok.csv')
    _csv(ok, [(0.0, -2.2), (3.5, 0.0), (7.1, 2.25)])
    m = compute_episode_metrics(ok, (7.2, 2.3), 0.25)
    assert m['reached'] and not m['collision']
    assert m['path_length_m'] > 5.0

    hit = str(tmp_path / 'hit.csv')
    _csv(hit, [(0.0, -2.2), (1.0, -2.2)], min_scan=0.05)
    m = compute_episode_metrics(hit, (7.2, 2.3), 0.25)
    assert not m['reached'] and m['collision']


def test_summarize_collects_and_aggregates(tmp_path):
    ep_dir = tmp_path / 'diag_lr_ur'
    ep_dir.mkdir()
    _csv(str(ep_dir / 'nav2.csv'), [(0.0, -2.2), (7.1, 2.25)])
    (ep_dir / 'nav2.json').write_text(json.dumps({
        'episode': 'diag_lr_ur', 'method': 'nav2', 'success': True,
        'leg_exit_code': 0,
        'metrics': compute_episode_metrics(str(ep_dir / 'nav2.csv'), (7.2, 2.3), 0.25),
    }))
    rows = collect(str(tmp_path))
    assert len(rows) == 1 and rows[0]['method'] == 'nav2'
    agg = aggregate(reshape_for_aggregate(rows))
    assert agg['nav2']['success_rate'] == 1.0
    assert agg['nav2']['collision_rate'] == 0.0
