#!/usr/bin/env python3
"""Stop the recorded Nav2/method launchers and their children (PID-reuse guarded).

Mirrors factory_slam/stop_chain.py, but reads roles from argv so the eval
orchestration can stop method nodes (hybrid/e2e/recorder) the same way:

    python3 nav2_factory/stop_nav.py nav hybrid e2e
"""
import os
import pathlib
import signal
import sys
import time

BASE = pathlib.Path(os.environ.get('FACTORY_LOCK_DIR', '/home/admin/.cache/factory_slam'))


def stat(pid):
    try:
        fields = pathlib.Path(f'/proc/{pid}/stat').read_text().split(') ', 1)[1].split()
        return int(fields[1]), fields[19], fields[0]
    except (OSError, IndexError):
        return None


def main(roles):
    roots = []
    for role in roles:
        try:
            pid, birth = (BASE / f'{role}.pid').read_text().split()
            pid = int(pid)
            item = stat(pid)
            if item and item[1] == birth:
                roots.append(pid)
        except (OSError, ValueError):
            pass

    all_procs = {int(p.name): stat(int(p.name)) for p in pathlib.Path('/proc').iterdir()
                 if p.name.isdigit()}
    selected = set(roots)
    while True:
        children = {p for p, s in all_procs.items() if s and s[0] in selected}
        if children <= selected:
            break
        selected |= children

    identities = {p: all_procs[p][1] for p in selected if all_procs.get(p)}
    for sig, delay in [(signal.SIGTERM, 5), (signal.SIGINT, 3), (signal.SIGKILL, 1)]:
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
    print(f'Stopped recorded processes for {roles}:', sorted(selected))


if __name__ == '__main__':
    main(sys.argv[1:] or ['nav'])
