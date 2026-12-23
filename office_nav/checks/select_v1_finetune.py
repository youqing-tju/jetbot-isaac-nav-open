"""Select a V1 fine-tuning candidate without opening any frozen test split."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
from pathlib import Path

from office_nav.fusion.evidence import (
    dynamic_retained,
    select_v1_candidate,
    v1_candidate_sort_key,
    v1_stage_pass,
)
from office_nav.fusion.release import write_model_manifest
from .check_fusion_evaluation import validate_evaluation_report


STEPS = (1_053_696, 1_107_456, 1_161_216, 1_214_976, 1_247_232)
SPLITS = ("dynamic", "v1", "composite")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read_report(path: Path, expected_step: int, split: str, model: Path) -> dict:
    report = json.loads(path.read_text(encoding="utf-8"))
    validate_evaluation_report(report)
    if Path(report["task_file"]).stem != f"{split}_validation":
        raise ValueError(f"Unexpected {split} report source: {report['task_file']}")
    if report.get("candidate_selection_eligible") is not True:
        raise ValueError("Depth-ablation or otherwise ineligible report cannot be selected")
    if int(report["model_steps"]) != expected_step:
        raise ValueError("Report model steps do not match its checkpoint")
    digest = _sha256(model)
    if report["weight_sha256"] != digest:
        raise ValueError("Report weight hash does not match its checkpoint")
    return report


def select_run(run: Path, parent_baseline: Path) -> dict:
    run = Path(run)
    parent_baseline = Path(parent_baseline)
    config = json.loads((run / "config.json").read_text(encoding="utf-8"))
    candidates = []
    for step in STEPS:
        model = run / f"checkpoints/checkpoint_{step}_steps.zip"
        candidate = {
            "step": step,
            "model_steps": step,
            "model": str(model),
            "weight_sha256": _sha256(model),
            "reports": {},
            "report_sha256": {},
        }
        for split in SPLITS:
            path = run / f"eval_{step}_{split}.json"
            report = _read_report(path, step, split, model)
            candidate[split] = {
                "task_count": report["task_count"],
                "summary": report["summary"],
            }
            candidate["reports"][split] = str(path)
            candidate["report_sha256"][split] = _sha256(path)
        candidate["dynamic_retained"] = dynamic_retained(candidate)
        candidate["stage_pass"] = v1_stage_pass(candidate)
        candidate["sort_key"] = (
            [
                None if isinstance(value, float) and not math.isfinite(value) else value
                for value in v1_candidate_sort_key(candidate)
            ]
            if candidate["dynamic_retained"]
            else None
        )
        candidates.append(candidate)

    try:
        selected = select_v1_candidate(candidates)
    except ValueError:
        selected = None
    stage_pass = bool(selected is not None and v1_stage_pass(selected))
    best = run / "best.zip"
    if stage_pass:
        shutil.copyfile(selected["model"], best)
        write_model_manifest(
            run,
            best,
            config["mode"],
            config["code_commit"],
            short_training=False,
            formal_training_completed=True,
            fine_tuning=config.get("fine_tuning"),
        )
    elif best.exists():
        raise ValueError("A stale best.zip exists although stage acceptance failed")

    parent = {}
    for split in SPLITS:
        path = parent_baseline / f"eval_parent_{split}.json"
        report = json.loads(path.read_text(encoding="utf-8"))
        validate_evaluation_report(report)
        if report.get("test_split_accessed") is not False:
            raise ValueError("Parent baseline accessed a frozen test split")
        parent[split] = {
            "report": str(path),
            "report_sha256": _sha256(path),
            "task_count": report["task_count"],
            "summary": report["summary"],
        }
    output = {
        "schema_version": 1,
        "mode": config["mode"],
        "code_commit": config["code_commit"],
        "parent_model": config.get("parent_model"),
        "parent_weight_sha256": config.get("parent_weight_sha256"),
        "parent_baseline": parent,
        "candidates": candidates,
        "selected_step": selected["step"] if selected else None,
        "selected_model": selected["model"] if selected else None,
        "selected_weight_sha256": selected["weight_sha256"] if selected else None,
        "stage_pass": stage_pass,
        "best_zip": str(best) if stage_pass else None,
        "selection_rule": [
            "dynamic 7/7 with zero collision and zero timeout is mandatory",
            "V1+C1 exact successes descending",
            "V1+C1 collisions ascending",
            "V1+C1 timeouts ascending",
            "V1 exact successes descending",
            "V1+C1 mean position error ascending",
            "V1+C1 mean successful completion time ascending",
            "V1+C1 minimum clearance descending",
            "model steps ascending",
        ],
        "test_split_accessed": False,
    }
    path = run / "candidate_selection.json"
    path.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--parent-baseline", type=Path, required=True)
    args = parser.parse_args()
    selection = select_run(args.run, args.parent_baseline)
    print(
        "V1_CANDIDATE_SELECTION "
        + json.dumps(
            {
                "selected_step": selection["selected_step"],
                "stage_pass": selection["stage_pass"],
                "best_zip": selection["best_zip"],
            }
        )
    )


if __name__ == "__main__":
    main()
