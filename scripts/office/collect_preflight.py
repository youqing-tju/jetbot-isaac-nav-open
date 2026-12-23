#!/usr/bin/env python3
"""Collect reproducible Office preflight evidence without printing secrets."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import zipfile
from pathlib import Path


def run(command, cwd=None, check=False):
    result = subprocess.run(command, cwd=cwd, text=True, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, check=check)
    return {'command': command, 'returncode': result.returncode, 'output': result.stdout.strip()}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--package', default='/home/admin/jetbot_office_stage3_20261112.zip')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    root = Path(__file__).resolve().parents[2]
    data = root/'runs/office'
    manifest = json.loads((root/'PACKAGE_MANIFEST.json').read_text(encoding='utf-8'))
    current_bad = []
    for relative, meta in manifest['files'].items():
        path = root/relative
        if not path.is_file() or path.stat().st_size != meta['bytes'] or sha256(path) != meta['sha256']:
            current_bad.append(relative)
    package_bad = []
    with zipfile.ZipFile(args.package) as archive:
        for relative, meta in manifest['files'].items():
            member = 'jetbot-isaac-nav/'+relative
            try:
                payload = archive.read(member)
            except KeyError:
                package_bad.append(relative)
                continue
            if len(payload) != meta['bytes'] or hashlib.sha256(payload).hexdigest() != meta['sha256']:
                package_bad.append(relative)
    commands = [
        run(['git', 'rev-parse', 'HEAD'], root),
        run(['git', 'branch', '--show-current'], root),
        run(['git', 'status', '--short'], root),
        run(['id'], root),
        run(['uname', '-a'], root),
        run(['nvidia-smi'], root),
        run(['df', '-h', str(root), '/home'], root),
        run(['ps', '-eo', 'pid,ppid,user,lstart,cmd', '--sort=pid'], root),
        run(['python3', '-c', 'import sys,torch,stable_baselines3,gymnasium,cv2; print(sys.version); print(torch.__version__,stable_baselines3.__version__,gymnasium.__version__,cv2.__version__)'], root),
    ]
    report = {
        'created_utc': subprocess.check_output(['date', '-u', '+%Y-%m-%dT%H:%M:%SZ'], text=True).strip(),
        'hostname': platform.node(),
        'repo': str(root),
        'package_zip': {'path': args.package, 'sha256': sha256(args.package), 'bytes': Path(args.package).stat().st_size},
        'manifest': {'path': str(root/'PACKAGE_MANIFEST.json'), 'sha256': sha256(root/'PACKAGE_MANIFEST.json'),
                     'source_repository': manifest['source_repository'], 'source_commit': manifest['source_commit'],
                     'verified_files': len(manifest['files']),
                     'package_mismatches': package_bad,
                     'current_working_tree_mismatches': current_bad},
        'assets': {name: Path(path).exists() for name, path in {
            'isaac': '/home/admin/isaacsim/isaac-sim.sh',
            'jetbot_usd': '/home/admin/isaacsim_assets/Assets/Isaac/4.5/Isaac/Robots/Jetbot/jetbot.usd',
            'lidar_usd': '/home/admin/isaacsim_assets/Assets/Isaac/4.5/Isaac/Sensors/Slamtec/RPLidar_S2e.usd',
            'grscenes': str(data/'GRScenes/commercial_scenes'),
            'ros_install': str(data/'ros_install/setup.bash'),
            'weights_f1': str(data/'release_1109/ppo_f1.zip'),
            'weights_f4': str(data/'release_1109/ppo_f4.zip'),
        }.items()},
        'commands': commands,
    }
    (args.out/'preflight.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    lines = [f"created_utc: {report['created_utc']}", f"repo: {root}",
             f"package_sha256: {report['package_zip']['sha256']}",
             f"manifest_sha256: {report['manifest']['sha256']}",
             f"source_commit: {manifest['source_commit']}",
             f"manifest_verified_files: {len(manifest['files'])} package_mismatches={len(package_bad)}",
             f"current_working_tree_mismatches: {len(current_bad)}",
             'current_mismatch_paths:']
    lines.extend('  '+item for item in current_bad)
    for key, value in report['assets'].items():
        lines.append(f'asset_{key}: {value}')
    for item in commands:
        lines.extend(['', '$ '+' '.join(item['command']), f"rc={item['returncode']}", item['output']])
    (args.out/'preflight.txt').write_text('\n'.join(lines)+'\n', encoding='utf-8')


if __name__ == '__main__':
    main()
