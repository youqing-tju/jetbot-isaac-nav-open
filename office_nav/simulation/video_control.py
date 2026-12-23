"""File-based handshake between the evaluator and Isaac's internal recorder."""
import json
import os
import time
from pathlib import Path


def write_command(path, command, run_id, **payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    body = dict(command=command, run_id=run_id, command_id=time.time_ns(), **payload)
    tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(body), encoding='utf-8')
    os.replace(tmp, path)
    return body['command_id']


def read_status(path):
    try:
        return json.loads(Path(path).read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return {}
