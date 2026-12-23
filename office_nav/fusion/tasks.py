"""Frozen navigation tasks derived from the student2 source handoff."""

from __future__ import annotations

import argparse
import csv
import copy
import json
import math
import os
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "archive/handoffs/office_student2_20261124"
CONFIG_DIR = ROOT / "office_nav/configs/fusion"
CART_CYCLE_S = 3.19 / 0.7 + 8.0 + 4.01 / 0.7 + 10.0
JOINT_TRAIN_FAMILIES = {"dynamic": {"T0", "T1", "T2"}, "v1": {"V1"}, "composite": {"C1"}}
JOINT_STAGE_WEIGHTS = {"a": (0.50, 0.40, 0.10), "b": (0.45, 0.35, 0.20), "c": (0.40, 0.30, 0.30)}


@dataclass(frozen=True)
class TaskSpec:
    id: str
    family: str
    start_xy: tuple[float, float]
    start_yaw_deg: float
    goal_xy: tuple[float, float]
    goal_yaw_deg: float
    cart_mode: str
    phase: float
    seed: int
    max_steps: int
    map_mode: str
    obstacle: dict[str, Any] | None = None
    phase_range: tuple[float, float] | None = None
    phase_strata: tuple[tuple[float, float], ...] | None = None
    sample_weight: float = 1.0
    obstacle_sampling: dict[str, list[float]] | None = None


def _validate_v1_obstacle(obstacle: dict[str, Any]) -> None:
    center = obstacle["center"]
    size = obstacle["size"]
    if len(center) != 3 or len(size) != 3 or any(float(v) <= 0 for v in size):
        raise ValueError("V1 obstacle must have non-zero 3D volume")
    if float(center[2]) + float(size[2]) / 2 >= 0.20:
        raise ValueError("V1 obstacle must remain below the 0.20 m lidar plane")
    if not 0.75 <= float(center[0]) <= 1.47:
        raise ValueError("V1 obstacle lies outside the corridor laterally")
    if not -11.0 <= float(center[1]) <= -9.9:
        raise ValueError("V1 obstacle lies outside the corridor longitudinally")


def _from_dict(data: dict[str, Any]) -> TaskSpec:
    task = TaskSpec(
        id=str(data["id"]),
        family=str(data["family"]),
        start_xy=tuple(float(v) for v in data["start_xy"]),
        start_yaw_deg=float(data["start_yaw_deg"]),
        goal_xy=tuple(float(v) for v in data["goal_xy"]),
        goal_yaw_deg=float(data["goal_yaw_deg"]),
        cart_mode=str(data["cart_mode"]),
        phase=float(data["phase"]),
        seed=int(data["seed"]),
        max_steps=int(data["max_steps"]),
        map_mode=str(data["map_mode"]),
        obstacle=data.get("obstacle"),
        phase_range=tuple(data["phase_range"]) if data.get("phase_range") else None,
        phase_strata=(
            tuple(tuple(interval) for interval in data["phase_strata"])
            if data.get("phase_strata")
            else None
        ),
        sample_weight=float(data.get("sample_weight", 1.0)),
        obstacle_sampling=data.get("obstacle_sampling"),
    )
    if task.map_mode != "B":
        raise ValueError("This training preparation freeze only supports map mode B")
    if task.max_steps <= 0:
        raise ValueError("Task max_steps must be positive")
    if not math.isfinite(task.sample_weight) or task.sample_weight <= 0:
        raise ValueError("Task sample_weight must be finite and positive")
    if task.obstacle is not None and task.family in {"V1", "C1"}:
        _validate_v1_obstacle(task.obstacle)
    return task


def sample_obstacle(task: TaskSpec, rng) -> dict[str, Any] | None:
    """Sample one declared training obstacle, or preserve its frozen geometry."""
    obstacle = copy.deepcopy(task.obstacle)
    if obstacle is None or task.obstacle_sampling is None:
        return obstacle
    if rng is None:
        raise ValueError("Obstacle sampling requires a random generator")
    sampling = task.obstacle_sampling
    fields = ("center_x", "center_y", "size_x", "size_y", "height")
    if set(sampling) != set(fields):
        raise ValueError("Obstacle sampling must declare exactly five scalar ranges")
    values = {}
    for field in fields:
        low, high = sampling[field]
        values[field] = float(rng.uniform(float(low), float(high)))
    obstacle.update(
        kind="box",
        center=[values["center_x"], values["center_y"], values["height"] / 2],
        size=[values["size_x"], values["size_y"], values["height"]],
    )
    _validate_v1_obstacle(obstacle)
    return obstacle


def sample_phase(task: TaskSpec, rng) -> float:
    """Sample a cycle phase from seconds, or return a frozen task phase."""
    if task.phase_strata is not None:
        index = int(rng.integers(0, len(task.phase_strata)))
        low, high = task.phase_strata[index]
        return float(rng.uniform(low, high)) / CART_CYCLE_S
    if task.phase_range is not None:
        low, high = task.phase_range
        return float(rng.uniform(low, high)) / CART_CYCLE_S
    return task.phase


def load_tasks(path: str | Path, *, expected_split: str | None = None) -> list[TaskSpec]:
    """Load one immutable task split and reject duplicate IDs."""
    with Path(path).open(encoding="utf-8") as fh:
        payload = json.load(fh)
    if expected_split is not None and (
        not isinstance(payload, dict) or payload.get("split") != expected_split
    ):
        raise ValueError(f"Expected {expected_split} task payload: {path}")
    rows = payload["tasks"] if isinstance(payload, dict) else payload
    tasks = [_from_dict(row) for row in rows]
    ids = [task.id for task in tasks]
    if len(ids) != len(set(ids)):
        raise ValueError(f"Duplicate task IDs in {path}")
    return tasks


def canonical_joint_config_file(path: str | Path, expected: Path) -> Path:
    candidate = Path(path)
    if Path(os.path.abspath(candidate)) != expected or candidate.resolve() != expected:
        raise ValueError(f"Joint avoidance requires canonical task file {expected}: {path}")
    return expected


def write_joint_train_configs(config_dir: str | Path = CONFIG_DIR) -> tuple[Path, ...]:
    """Build the joint curriculum solely from the three canonical training inputs."""
    config = Path(config_dir).resolve()
    groups = []
    for role, families in JOINT_TRAIN_FAMILIES.items():
        source = config / f"{role}_train.json"
        tasks = load_tasks(canonical_joint_config_file(source, source), expected_split="train")
        if len(tasks) != 9 or {task.family for task in tasks} != families:
            raise ValueError(f"Unexpected training task membership in {source}")
        groups.append(tasks)
    if len({task.id for group in groups for task in group}) != 27:
        raise ValueError("Joint training task IDs must be unique across groups")

    paths = []
    for stage, ratios in JOINT_STAGE_WEIGHTS.items():
        path = config / f"joint_stage_{stage}_train.json"
        canonical_joint_config_file(path, path)
        payload = {"schema_version": 2, "split": "train", "map_mode": "B", "joint_stage": stage}
        weighted = []
        for group, ratio in zip(groups, ratios, strict=True):
            total = sum(task.sample_weight for task in group)
            weighted.extend(replace(task, sample_weight=task.sample_weight * ratio / total) for task in group)
        payload["tasks"] = [asdict(task) for task in weighted]
        path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8", newline="\n")
        paths.append(path)
    return tuple(paths)


def sequential_task_indices(cursor: int, count: int, task_count: int) -> list[int]:
    """Return one deterministic pass through task indices without repetition."""
    if task_count <= 0 or count < 0 or cursor < 0:
        raise ValueError("Expected positive task_count and non-negative cursor/count")
    return [(cursor + offset) % task_count for offset in range(count)]


def localize_task(task: TaskSpec, rng=None) -> dict[str, Any]:
    """Translate one Office task into its lightweight training-room coordinates."""
    anchor = task.start_xy
    obstacle = sample_obstacle(task, rng)
    if obstacle is not None:
        obstacle["center"][0] -= anchor[0]
        obstacle["center"][1] -= anchor[1]
    return {
        "id": task.id,
        "family": task.family,
        "start_xy": (0.0, 0.0),
        "start_yaw_deg": task.start_yaw_deg,
        "goal_xy": (task.goal_xy[0] - anchor[0], task.goal_xy[1] - anchor[1]),
        "goal_yaw_deg": task.goal_yaw_deg,
        "cart_mode": task.cart_mode,
        "cart_lane_y": -10.56 - anchor[1],
        "phase": sample_phase(task, rng) if rng is not None else task.phase,
        "seed": task.seed,
        "max_steps": task.max_steps,
        "map_mode": task.map_mode,
        "obstacle": obstacle,
    }


def write_v1_mix_configs(output_dir: str | Path = CONFIG_DIR) -> None:
    """Build mixed fine-tuning splits without opening any frozen test config."""
    output = Path(output_dir)
    dynamic_train = load_tasks(output / "dynamic_train.json")
    dynamic_validation = load_tasks(output / "dynamic_validation.json")
    v1_train = load_tasks(output / "v1_train.json")
    v1_validation = load_tasks(output / "v1_validation.json")
    dynamic_templates = {task.id: task for task in dynamic_train}
    cart_templates = ("T1-R01", "T2-R01", "T1-R02", "T2-R02", "T1-R03", "T2-R03")

    composite_train = []
    for index, template in enumerate(v1_train):
        cart = dynamic_templates[cart_templates[index % len(cart_templates)]]
        obstacle = copy.deepcopy(template.obstacle)
        obstacle["center"][1] += 0.12
        width = (0.24, 0.28, 0.32)[index % 3]
        depth = (0.26, 0.28, 0.30)[(index // 3) % 3]
        height = (0.10, 0.12, 0.14)[index % 3]
        obstacle["size"] = [width, depth, height]
        obstacle["center"][2] = height / 2
        x, y, _ = obstacle["center"]
        sampling = {
            "center_x": [x - 0.04, x + 0.04],
            "center_y": [y - 0.04, y + 0.04],
            "size_x": [width - 0.02, width + 0.02],
            "size_y": [depth - 0.02, depth + 0.02],
            "height": [height - 0.02, height + 0.02],
        }
        task = replace(
            template,
            id=f"C1-T{index + 1:02d}",
            family="C1",
            cart_mode="timeline",
            phase=cart.phase,
            max_steps=800,
            obstacle=obstacle,
            phase_range=cart.phase_range,
            phase_strata=cart.phase_strata,
            obstacle_sampling=sampling,
        )
        _validate_v1_obstacle(task.obstacle)
        composite_train.append(task)

    composite_validation = []
    for index, (template, seconds) in enumerate(
        zip(v1_validation, (12.757, 8.557, 15.157), strict=True)
    ):
        obstacle = copy.deepcopy(template.obstacle)
        obstacle["center"][1] += 0.12
        composite_validation.append(
            replace(
                template,
                id=f"C1-V{index + 1:02d}",
                family="C1",
                cart_mode="timeline",
                phase=seconds / CART_CYCLE_S,
                max_steps=800,
                obstacle=obstacle,
                phase_range=None,
                phase_strata=None,
                obstacle_sampling=None,
            )
        )

    mixed_train = [replace(task, sample_weight=2.0) for task in dynamic_train]
    mixed_train += [replace(task, sample_weight=1.0) for task in v1_train]
    mixed_train += [replace(task, sample_weight=1.0) for task in composite_train]
    mixed_validation = [
        replace(task, sample_weight=1.0)
        for task in dynamic_validation + v1_validation + composite_validation
    ]
    payloads = {
        "composite_train.json": composite_train,
        "composite_validation.json": composite_validation,
        "v1_mix_train.json": mixed_train,
        "v1_mix_validation.json": mixed_validation,
    }
    for filename, tasks in payloads.items():
        split = "validation" if filename.endswith("_validation.json") else "train"
        payload = {
            "schema_version": 2,
            "split": split,
            "map_mode": "B",
            "tasks": [asdict(task) for task in tasks],
        }
        (output / filename).write_text(
            json.dumps(payload, indent=2) + "\n", encoding="utf-8"
        )


def _source_tasks() -> dict[str, list[TaskSpec]]:
    groups = {}
    for split in ("train", "validation", "test"):
        with (SOURCE / f"{split}.csv").open(encoding="utf-8", newline="") as fh:
            rows = list(csv.DictReader(fh))
        tasks = []
        for row in rows:
            start = (float(row["start_x"]), float(row["start_y"]))
            goal = (float(row["goal_x"]), float(row["goal_y"]))
            tasks.append(
                TaskSpec(
                    id=row["id"],
                    family=row["id"].split("-")[0],
                    start_xy=start,
                    start_yaw_deg=float(row["yaw_deg"]),
                    goal_xy=goal,
                    goal_yaw_deg=math.degrees(math.atan2(goal[1] - start[1], goal[0] - start[0])),
                    cart_mode=row["cart_mode"],
                    phase=float(row["phase"]),
                    seed=int(row["seed"]),
                    max_steps=int(row["max_steps"]),
                    map_mode="B",
                )
            )
        groups[split] = tasks
    return groups


def _v1_groups(source: dict[str, list[TaskSpec]]) -> dict[str, list[TaskSpec]]:
    variants = {
        "train": [
            (1.11 + dx, -10.45 + dy, 0.28, 0.12)
            for dy in (-0.12, 0.0, 0.12)
            for dx in (-0.09, 0.0, 0.09)
        ],
        "validation": [
            (1.04, -10.51, 0.26, 0.10),
            (1.11, -10.45, 0.28, 0.12),
            (1.18, -10.39, 0.30, 0.14),
        ],
        "test": [
            (1.02, -10.55, 0.24, 0.11),
            (1.15, -10.41, 0.30, 0.13),
            (1.09, -10.32, 0.26, 0.10),
        ],
    }
    prefixes = {"train": "T", "validation": "V", "test": "E"}
    groups = {}
    for split, rows in variants.items():
        templates = [task for task in source[split] if task.family == "T1"]
        groups[split] = []
        for index, (x, y, width, height) in enumerate(rows):
            template = templates[index % len(templates)]
            task = replace(
                template,
                id=f"V1-{prefixes[split]}{index + 1:02d}",
                family="V1",
                cart_mode="park_east",
                phase=0.0,
                max_steps=600,
                obstacle={
                    "kind": "box",
                    "center": [x, y, height / 2],
                    "size": [width, 0.28, height],
                },
            )
            _validate_v1_obstacle(task.obstacle)
            groups[split].append(task)
    return groups


def _r1_groups() -> dict[str, list[TaskSpec]]:
    groups = {}
    prefixes = {"train": "T", "validation": "V", "test": "E"}
    counts = {"train": 9, "validation": 3, "test": 3}
    for split, count in counts.items():
        tasks = []
        for index in range(count):
            dx = (-0.06, 0.0, 0.06)[index % 3]
            start_y = -10.04 - 0.03 * (index // 3)
            start = (1.11 + dx, start_y)
            goal = (1.11 - dx, -11.38 - 0.02 * (index % 2))
            tasks.append(
                TaskSpec(
                    id=f"R1-{prefixes[split]}{index + 1:02d}",
                    family="R1",
                    start_xy=start,
                    start_yaw_deg=90.0,
                    goal_xy=goal,
                    goal_yaw_deg=-90.0,
                    cart_mode="park_east",
                    phase=0.0,
                    seed=1,
                    max_steps=800,
                    map_mode="B",
                    obstacle={
                        "kind": "box",
                        "center": [1.11, -9.76, 0.15],
                        "size": [0.72, 0.12, 0.30],
                    },
                )
            )
        groups[split] = tasks
    return groups


def _dynamic_groups(source: dict[str, list[TaskSpec]]) -> dict[str, list[TaskSpec]]:
    groups = {
        "train": [task for task in source["train"] if task.family == "T0"],
        "validation": [],
        "test": [],
    }
    t2_edges = np.linspace(4.557, 12.557, 4)
    t2_strata = tuple((float(t2_edges[i]), float(t2_edges[i + 1])) for i in range(3))
    for family in ("T1", "T2"):
        for index, template in enumerate(task for task in source["train"] if task.family == family):
            groups["train"].append(
                replace(
                    template,
                    id=f"{family}-R{index + 1:02d}",
                    phase=(12.557 if family == "T1" else 4.557) / CART_CYCLE_S,
                    phase_range=(12.557, 15.557) if family == "T1" else None,
                    phase_strata=t2_strata if family == "T2" else None,
                )
            )
    fixed_seconds = {
        "validation": {
            "T1": (12.757, 13.957, 15.157),
            "T2": (5.107, 8.557, 12.057),
        },
        "test": {
            "T1": (12.957, 14.357, 15.457),
            "T2": (5.607, 9.057, 12.357),
        },
    }
    prefixes = {"validation": "V", "test": "E"}
    for split in ("validation", "test"):
        groups[split].extend(task for task in source[split] if task.family == "T0")
        for family in ("T1", "T2"):
            template = next(task for task in source[split] if task.family == family)
            for index, seconds in enumerate(fixed_seconds[split][family]):
                groups[split].append(
                    replace(
                        template,
                        id=f"{family}-{prefixes[split]}{index + 1:02d}",
                        phase=seconds / CART_CYCLE_S,
                        phase_range=None,
                        phase_strata=None,
                    )
                )
    return groups


def write_configs(output_dir: str | Path = CONFIG_DIR, dynamic_only: bool = False) -> None:
    """Regenerate all frozen JSON files without reading any test split for training."""
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    source = _source_tasks()
    groups = {"dynamic_": _dynamic_groups(source)}
    if not dynamic_only:
        groups.update({"": source, "v1_": _v1_groups(source), "r1_": _r1_groups()})
    for prefix, splits in groups.items():
        for split, tasks in splits.items():
            path = output / f"{prefix}{split}.json"
            payload = {
                "schema_version": 2 if prefix == "dynamic_" else 1,
                "split": split,
                "map_mode": "B",
                "tasks": [asdict(task) for task in tasks],
            }
            path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default=str(CONFIG_DIR))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dynamic-only", action="store_true")
    mode.add_argument("--joint", action="store_true")
    args = parser.parse_args()
    if args.joint:
        write_joint_train_configs(args.output)
    else:
        write_configs(args.output, dynamic_only=args.dynamic_only)


if __name__ == "__main__":
    main()
