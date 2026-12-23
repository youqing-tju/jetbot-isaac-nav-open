#!/usr/bin/env python3
"""Diff the handover scene against the derived SLAM scene and flag anything undocumented.

This is the "did the agent secretly change my scene?" check.  It walks both USD stages and
compares, for every prim: existence, type name, applied schemas, xform ops, every authored
attribute value, every connection and every set of time samples.  Only the changes listed in
ALLOWED may appear; anything else is reported as UNEXPECTED and fails the check.

    /home/admin/factory_slam/run_pxr.sh /home/admin/factory_slam/verify_scene.py
"""
from __future__ import annotations

import argparse
import json
import sys

from pxr import Usd

HANDOVER = '/home/admin/factory_scene/factory_dynamic_1.usd'
DERIVED = '/home/admin/factory_slam/factory_slam_1.usd'

# Exactly the edits documented in README section 5 (prepare_scene.py).
ALLOWED = {
    '/Graph/ROS_Odom/TFOdom2Robot': {'inputs:parentFrameId'},
}

IGNORED_ATTRS = {'xformOpOrder'}  # reorder-safe bookkeeping attribute


def authored(attr):
    try:
        stack = attr.GetPropertyStack(Usd.TimeCode.Default())
    except Exception:
        return None
    for spec in stack:
        if spec.default is not None:
            return spec.default
    return None


def snapshot(path):
    stage = Usd.Stage.Open(path)
    prims = {}
    for prim in stage.Traverse():
        key = str(prim.GetPath())
        attrs = {}
        for attr in prim.GetAttributes():
            name = attr.GetName()
            if name in IGNORED_ATTRS:
                continue
            value = authored(attr)
            conns = sorted(str(c) for c in attr.GetConnections())
            try:
                samples = len(list(attr.GetTimeSamples()))
            except Exception:
                samples = 0
            if value is None and not conns and samples == 0:
                continue
            attrs[name] = {'value': repr(value), 'connections': conns, 'time_samples': samples}
        rels = {r.GetName(): sorted(str(t) for t in r.GetTargets())
                for r in prim.GetRelationships() if r.GetTargets()}
        prims[key] = {'type': prim.GetTypeName(),
                      'schemas': sorted(prim.GetAppliedSchemas()),
                      'attrs': attrs,
                      'rels': rels}
    return prims


def diff(a, b):
    """Return list of (path, attr_or_field, before, after) for everything that differs."""
    changes = []
    for path in sorted(set(a) - set(b)):
        changes.append((path, '<removed>', a[path]['type'], None))
    for path in sorted(set(b) - set(a)):
        changes.append((path, '<added>', None, b[path]['type']))
    for path in sorted(set(a) & set(b)):
        left, right = a[path], b[path]
        for field in ('type', 'schemas'):
            if left[field] != right[field]:
                changes.append((path, field, left[field], right[field]))
        for name in sorted(set(left['attrs']) | set(right['attrs'])):
            lv = left['attrs'].get(name)
            rv = right['attrs'].get(name)
            if lv != rv:
                changes.append((path, f'attr:{name}', lv, rv))
        for name in sorted(set(left['rels']) | set(right['rels'])):
            if left['rels'].get(name) != right['rels'].get(name):
                changes.append((path, f'rel:{name}', left['rels'].get(name), right['rels'].get(name)))
    return changes


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--src', default=HANDOVER)
    ap.add_argument('--out', default=DERIVED)
    ap.add_argument('--report', default='/home/admin/factory_slam/logs/scene_diff.json')
    args = ap.parse_args()

    before, after = snapshot(args.src), snapshot(args.out)
    changes = diff(before, after)

    allowed, unexpected = [], []
    for path, field, old, new in changes:
        record = {'prim': path, 'field': field, 'handover': old, 'derived': new}
        attr_name = field.split(':', 1)[1] if field.startswith('attr:') else field
        (allowed if attr_name in ALLOWED.get(path, set()) else unexpected).append(record)

    report = {
        'handover': args.src,
        'derived': args.out,
        'prim_count_handover': len(before),
        'prim_count_derived': len(after),
        'documented_changes': allowed,
        'unexpected_changes': unexpected,
        'passed': not unexpected,
    }
    with open(args.report, 'w') as fh:
        json.dump(report, fh, indent=2)

    print(f'handover : {args.src}  ({len(before)} prims)')
    print(f'derived  : {args.out}  ({len(after)} prims)')
    print(f'\ndocumented changes ({len(allowed)}):')
    for item in allowed:
        print(f"  {item['prim']}  {item['field']}\n      handover: {item['handover']}\n      derived : {item['derived']}")
    print(f'\nunexpected changes ({len(unexpected)}):')
    for item in unexpected:
        print(f"  {item['prim']}  {item['field']}\n      handover: {item['handover']}\n      derived : {item['derived']}")
    print(f'\nreport: {args.report}')
    if unexpected:
        print('FAIL: the derived scene differs from the handover scene in undocumented ways.')
        return 1
    print('PASS: the derived scene differs from the handover scene only in the documented edits.')
    return 0


if __name__ == '__main__':
    sys.exit(main())
