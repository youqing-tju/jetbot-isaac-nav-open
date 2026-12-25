#!/usr/bin/env python3
"""Stop only the recorded factory launchers and their children, guarding against PID reuse."""
import os
import pathlib
import signal
import time

ROLES = ['rviz', 'slam', 'scan', 'isaac']
# Parallel instances (2026-10-11): FACTORY_LOCK_DIR may override lock directory; pid filenames carry instance suffixes
# (<role>.<instance>.pid), so scan directory while preserving compatibility with old <role>.pid.
BASE = pathlib.Path(os.environ.get('FACTORY_LOCK_DIR', '/home/admin/.cache/factory_slam'))


def stat(pid):
    try:
        fields = pathlib.Path(f'/proc/{pid}/stat').read_text().split(') ', 1)[1].split()
        return int(fields[1]), fields[19], fields[0]
    except (OSError, IndexError):
        return None


roots = []
candidates = []
for role in ROLES:
    candidates.append(BASE / f'{role}.pid')
    candidates.extend(sorted(BASE.glob(f'{role}.*.pid')))

for path in candidates:
    try:
        pid, birth = path.read_text().split()
        pid = int(pid)
        item = stat(pid)
        if item and item[1] == birth:
            roots.append(pid)
    except (OSError, ValueError):
        pass

all_procs = {int(p.name): stat(int(p.name)) for p in pathlib.Path('/proc').iterdir() if p.name.isdigit()}
selected = set(roots)
while True:
    children = {p for p, s in all_procs.items() if s and s[0] in selected}
    if children <= selected:
        break
    selected |= children

identities = {p: all_procs[p][1] for p in selected if all_procs.get(p)}
for sig, delay in [(signal.SIGTERM, 5), (signal.SIGKILL, 1)]:
    for pid, birth in identities.items():
        s = stat(pid)
        if s and s[1] == birth and s[2] != 'Z':
            try:
                os.kill(pid, sig)
            except ProcessLookupError:
                pass
    deadline = time.monotonic() + delay
    while time.monotonic() < deadline:
        if not any(stat(p) and stat(p)[2] != 'Z' for p in identities):
            break
        time.sleep(.1)
print('Stopped recorded factory SLAM processes:', sorted(selected))
