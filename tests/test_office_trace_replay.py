import hashlib
import json
from types import SimpleNamespace

import pytest

from rgbd_stage.replay_verified_office import verify


def test_contact_replay_must_be_requested_and_match_the_last_simulation_step(tmp_path):
    suite = tmp_path / "suite.json"
    trace = tmp_path / "trace.jsonl"
    result = tmp_path / "result.json"
    suite.write_text("{}", encoding="utf-8")
    rows = [
        {"step": 1, "collision": False, "contacts": [], "gate_pass_s": {}},
        {"step": 2, "collision": True, "contacts": ["/World/Collision/Furniture/box_0033"], "gate_pass_s": {}},
    ]
    trace.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    result.write_text(json.dumps({
        "suite_sha256": hashlib.sha256(suite.read_bytes()).hexdigest(),
        "episodes": [{"outcome": "collision", "terminal": rows[-1]}],
    }), encoding="utf-8")
    args = SimpleNamespace(result=result, trace=trace, suite=suite, allow_collision=False)
    with pytest.raises(ValueError):
        verify(args)

    args.allow_collision = True
    _, case, actual_rows = verify(args)
    assert case["outcome"] == "collision"
    assert actual_rows == rows

    rows[0]["collision"] = True
    trace.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    with pytest.raises(ValueError):
        verify(args)
