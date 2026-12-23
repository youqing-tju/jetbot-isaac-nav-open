#!/usr/bin/env python3
"""Static three-plan table with explicit n / criterion / round ids / gaps.

Reads eval/results/isaac_<PLAN>_static_r<N>_summary.json (produced by
eval/isaac_policy_eval.py or eval/recompute_isaac_summary.py) and prints a table
that is unambiguous for a third party:
  * n and the exact round ids included,
  * the primary criterion (tol_used, default 0.35) plus the 0.2 figure,
  * any round that is missing a CSV / summary / nav log.
"""
from __future__ import annotations

import glob
import json
import os

REPO = '/home/admin/jetbot-isaac-nav'
RES = os.path.join(REPO, 'eval', 'results')
NAMES = {'A': 'A 纯规则 (Nav2 + DWB)', 'B': 'B 规则+RL (A* + 策略)',
         'C': 'C 纯 RL (策略直驱)'}


def navlog_present(tag):
    p = os.path.join(RES, 'logs', f'nav_{tag}.log')
    t = os.path.join(RES, 'logs', f'nav_{tag}.txt')
    return os.path.exists(p) or os.path.exists(t)


def main():
    plans = {}
    for f in sorted(glob.glob(os.path.join(RES, 'isaac_*_static_r*_summary.json'))):
        d = json.load(open(f))
        tag = d['tag']
        plan = tag.split('_')[0]
        plans.setdefault(plan, []).append((tag, d))

    print('| 方案 | n（轮次） | 成功@0.35 | 成功@0.2 | 终点误差 [m] | 最小间隙 [m] | 碰撞 | 仿真耗时 [s] |')
    print('|---|---|---|---|---|---|---|---|')
    for plan in ('A', 'B', 'C'):
        rs = plans.get(plan, [])
        if not rs:
            continue
        rs.sort(key=lambda kv: kv[0])
        ids = ', '.join(t.rsplit('_r', 1)[-1] for t, _ in rs)
        ok = [d for _, d in rs if d.get('reached_0.35')]
        ok02 = [d for _, d in rs if d.get('reached_0.2')]
        errs = ', '.join(f"{d['end_err_m']:.3f}" for _, d in rs)
        clr = ', '.join('-' if d.get('min_clear_m') is None else f"{d['min_clear_m']:.3f}"
                        for _, d in rs)
        coll = sum(1 for _, d in rs if d.get('collision'))
        sims = ', '.join(f"{d['sim_seconds']:.0f}" for _, d in rs)
        print(f"| {NAMES[plan]} | {len(rs)}（r{ids}） | **{len(ok)}/{len(rs)}** | "
              f"{len(ok02)}/{len(rs)} | {errs} | {clr} | {coll}/{len(rs)} | {sims} |")

    print()
    missing = []
    for plan, rs in plans.items():
        for tag, _ in rs:
            csv = os.path.join(RES, f'isaac_{tag}.csv')
            if not os.path.exists(csv):
                missing.append(f'{tag}: CSV 缺失')
            if not navlog_present(tag):
                missing.append(f'{tag}: nav 日志缺失')
    if missing:
        print('**缺口（未入库）：** ' + '; '.join(missing))
    else:
        print('**缺口：无** —— 上表每一轮都有 CSV + summary.json + nav 记录。')


if __name__ == '__main__':
    main()
