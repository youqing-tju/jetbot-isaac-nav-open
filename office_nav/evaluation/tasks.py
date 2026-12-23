"""Read fixed and explicit task configurations without importing ROS."""
import csv
import json
from pathlib import Path

from office_nav.envs.base import fixed_tasks


def load_tasks(path=None):
    if not path:
        return fixed_tasks()
    path = Path(path)
    if path.suffix.lower() == '.json':
        data = json.loads(path.read_text(encoding='utf-8'))
        return data.get('tasks', data) if isinstance(data, dict) else data
    with path.open(newline='', encoding='utf-8') as handle:
        return list(csv.DictReader(handle))
