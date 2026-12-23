"""Run the staged L+D training, fixed validation and release serially on one GPU."""

import argparse
import json
import os
import re
import subprocess
from pathlib import Path

from office_nav.checks.check_fusion_evaluation import read_joint_validation_report

from .joint_curriculum import (
    CHECKPOINT_INTERVAL, PPO_PARAMETERS, ROLLOUT_SIZE, SEGMENT_BOUNDARIES, STAGES,
    CheckpointResult, decide_segment, joint_run_root, planned_checkpoints, segment_for, task_file_binding,
)
from .release import publish_joint_release, read_joint_checkpoint, sha256_file, validate_joint_training_files, write_json_atomic
from .tasks import CONFIG_DIR, JOINT_STAGE_WEIGHTS


REPO = CONFIG_DIR.parents[2]
ROLE_COUNTS = {"dynamic": 7, "v1": 3, "composite": 3}
COUNT_FIELDS = ("started", "completed", "transitions")


def _read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _count_totals():
    return {field: dict.fromkeys(ROLE_COUNTS, 0) for field in COUNT_FIELDS}


def _adopted_rollouts(attempt_path, stage, initial, accepted):
    totals = _count_totals()
    if accepted == initial:
        return totals
    path = attempt_path / "evidence" / "rollouts.jsonl"
    with path.open(encoding="utf-8") as handle:
        for step in range(initial + ROLLOUT_SIZE, accepted + 1, ROLLOUT_SIZE):
            row = json.loads(handle.readline())
            if row.get("stage") != stage or row.get("model_steps") != step:
                raise ValueError(f"Rollout evidence is missing or out of order at {step}: {path}")
            for field, counts in totals.items():
                values = row[field]
                if set(values) != set(counts) or not all(type(v) is int and v >= 0 for v in values.values()):
                    raise ValueError(f"Invalid rollout group counts at {step}: {path}")
                for role, count in values.items():
                    counts[role] += count
            if sum(row["transitions"].values()) != ROLLOUT_SIZE:
                raise ValueError(f"Rollout evidence has an incorrect transition count at {step}: {path}")
    return totals


class JointRun:
    def __init__(self, directory, lab_python, *, code_commit, execute=None, lock_fd=None):
        self.directory = directory
        self.lab_python = str(lab_python)
        self.execute = self._execute_worker if execute is None else execute
        self.lock_fd = lock_fd
        self.file = directory / "joint_run.json"
        self.training = {}
        for stage in STAGES:
            path = CONFIG_DIR / f"joint_stage_{stage}_train.json"
            self.training[stage], self.validation = validate_joint_training_files(stage, path)
        self.contract = {
            "code_commit": code_commit,
            "run_root": str(directory),
            "smoke": False,
            "seed": 1,
            "num_envs": 256,
            "rollout_size": ROLLOUT_SIZE,
            "validation_files": {role: task_file_binding(path) for role, path in self.validation.items()},
            **PPO_PARAMETERS,
        }
        self.train_files = {stage: task_file_binding(path) for stage, path in self.training.items()}
        header = {
            "schema_version": 1, "mode": "depth", "contract": self.contract,
            "train_files": self.train_files, "test_split_accessed": False,
        }
        if self.file.exists():
            self.state = _read_json(self.file)
            if any(self.state.get(key) != value for key, value in header.items()):
                raise ValueError("Joint run contract changed since the first attempt")
        else:
            self.state = {**header, "status": "running", "segments": []}
            self._save()

    def _save(self):
        write_json_atomic(self.file, self.state)

    def _execute_worker(self, command, log):
        env = os.environ.copy()
        env.update(PYTHONPATH=str(REPO), PYTHONUTF8="1", OMNI_KIT_ALLOW_ROOT="1")
        with log.open("xb") as handle:
            subprocess.run(
                command, cwd=REPO, env=env, stdout=handle, stderr=subprocess.STDOUT,
                check=True, pass_fds=(self.lock_fd,) if self.lock_fd is not None else (),
            )

    def _segment_directory(self, segment):
        return self.directory / f"stage_{segment.stage}" / f"segment_{segment.start_steps}_{segment.target_steps}"

    def _segment_record(self, index, segment):
        records = self.state["segments"]
        identity = {"stage": segment.stage, "start_steps": segment.start_steps, "target_steps": segment.target_steps}
        if index == len(records):
            records.append({**identity, "attempts": [], "checkpoints": {}, "evaluations": {}, "decision": None})
            self._save()
        record = records[index]
        if any(record.get(key) != value for key, value in identity.items()):
            raise ValueError("Joint segment history differs from the curriculum decisions")
        return record

    def _checkpoints(self, segment, record, parent):
        points = planned_checkpoints(segment)
        directory = self._segment_directory(segment)
        candidates = {}
        inventory = {}
        totals = _count_totals()
        for number, attempt in enumerate(record["attempts"], 1):
            path = directory / f"attempt_{number}"
            initial = parent[1]["step"] if parent is not None else 0
            binding = {
                **self.contract, **self.train_files[segment.stage],
                "stage": segment.stage, "segment_start": segment.start_steps,
                "segment_target": segment.target_steps, "initial_steps": initial,
                "parent_model": str(parent[0]) if parent is not None else None,
                "parent_weight_sha256": parent[1]["weight_sha256"] if parent is not None else None,
            }
            if (
                attempt.get("number") != number or attempt.get("initial_steps") != initial
                or attempt.get("parent_weight_sha256") != binding["parent_weight_sha256"]
            ):
                raise ValueError(f"Incorrect lineage for training attempt: {path}")
            folders = (path / "checkpoints").glob("[0-9]*")
            found = sorted(int(folder.name) for folder in folders if folder.is_dir() and folder.name.isdigit())
            expected = tuple(step for step in points if step > initial)
            if tuple(found) != expected[: len(found)] or any(step in candidates for step in found):
                raise ValueError(f"Unexpected joint checkpoints in {path}")
            for step in found:
                model = path / "checkpoints" / str(step) / f"checkpoint_{step}_steps.zip"
                metadata = read_joint_checkpoint(model)
                if (
                    any(metadata.get(key) != value for key, value in binding.items())
                    or metadata.get("n_updates") != step // ROLLOUT_SIZE * PPO_PARAMETERS["n_epochs"]
                    or not re.fullmatch("[0-9a-f]{64}", metadata.get("policy_sha256", ""))
                ):
                    raise ValueError(f"Invalid lineage of committed joint checkpoint: {model}")
                inventory[str(step)] = {
                    "path": model.relative_to(self.directory).as_posix(),
                    "weight_sha256": metadata["weight_sha256"],
                    "policy_sha256": metadata["policy_sha256"],
                    "checkpoint_sha256": sha256_file(model.with_name("checkpoint.json")),
                }
                parent = candidates[step] = (model, metadata)
            accepted = found[-1] if found else initial
            attempt["accepted_through"] = accepted
            counts = _adopted_rollouts(path, segment.stage, initial, accepted)
            for field, values in counts.items():
                for role, count in values.items():
                    totals[field][role] += count
        for step, committed in record["checkpoints"].items():
            if inventory.get(step) != committed:
                raise ValueError(f"Previously committed joint checkpoint changed at {step}")
        record["checkpoints"] = inventory
        record["rollout_totals"] = totals
        self._save()
        return candidates

    def _train_segment(self, segment, record, parent):
        candidates = self._checkpoints(segment, record, parent)
        if segment.target_steps in candidates:
            return candidates
        if record["decision"] is not None:
            raise ValueError("A decided segment is missing its endpoint checkpoint")
        resume = next(reversed(candidates.values())) if candidates else parent
        directory = self._segment_directory(segment)
        directory.mkdir(parents=True, exist_ok=True)
        number = len(record["attempts"]) + 1
        path = directory / f"attempt_{number}"
        log = directory / f"train_attempt_{number}.log"
        if path.exists() or log.exists():
            raise FileExistsError(f"Joint attempt path was already used: {path}")
        initial = resume[1]["step"] if resume is not None else 0
        attempt = {
            "number": number, "initial_steps": initial, "accepted_through": initial,
            "parent_weight_sha256": resume[1]["weight_sha256"] if resume is not None else None,
            "exit_code": None, "log": log.relative_to(self.directory).as_posix(),
        }
        record["attempts"].append(attempt)
        self._save()
        command = [
            self.lab_python, "isaaclab_ext/train_office_fusion.py",
            "--joint-stage", segment.stage, "--joint-segment-start", str(segment.start_steps),
            "--steps", str(segment.target_steps), "--mode", "depth", "--seed", "1", "--num-envs", "256",
            "--rollout-size", str(ROLLOUT_SIZE), "--checkpoint-interval", str(CHECKPOINT_INTERVAL),
            "--train-file", str(self.training[segment.stage]), "--out", str(path), "--headless", "--enable_cameras",
        ]
        if resume is not None:
            command.extend(("--resume", str(resume[0])))
        print(f"JOINT_TRAIN_START stage={segment.stage} initial={initial} target={segment.target_steps} log={log}", flush=True)
        try:
            self.execute(command, log)
        except subprocess.CalledProcessError as error:
            attempt["exit_code"] = error.returncode
            self._checkpoints(segment, record, parent)
            raise
        attempt["exit_code"] = 0
        candidates = self._checkpoints(segment, record, parent)
        marker = path / "segment_complete.json"
        if segment.target_steps not in candidates or not marker.is_file():
            raise RuntimeError(f"Training did not commit its planned endpoint; see {log}")
        endpoint = candidates[segment.target_steps][1]
        if _read_json(marker) != {key: endpoint[key] for key in ("step", "weight_sha256", "n_updates")}:
            raise ValueError(f"Training completion marker does not match its endpoint: {marker}")
        return candidates

    def _evaluate_role(self, directory, role, model, checkpoint, recorded):
        task = self.validation[role]
        count = ROLE_COUNTS[role]
        if recorded is not None:
            report = (self.directory / recorded["report"]).resolve()
            if not report.is_relative_to(directory) or sha256_file(report) != recorded["sha256"]:
                raise ValueError(f"Previously committed joint evaluation changed: {report}")
            summary = read_joint_validation_report(report, task, checkpoint)["summary"]
            if summary != recorded["summary"]:
                raise ValueError(f"Run manifest differs from the fixed evaluation: {report}")
            return recorded

        directory.mkdir(parents=True, exist_ok=True)
        attempts = sorted(
            (path for path in directory.glob("attempt_*") if path.is_dir()),
            key=lambda path: int(path.name.removeprefix("attempt_")),
        )
        for attempt in reversed(attempts):
            report = attempt / "report.json"
            if report.is_file() and _read_json(report).get("task_count") == count:
                return self._bind_report(report, task, checkpoint)
        number = int(attempts[-1].name.removeprefix("attempt_")) + 1 if attempts else 1
        attempt = directory / f"attempt_{number}"
        attempt.mkdir()
        report = attempt / "report.json"
        command = [
            self.lab_python, "isaaclab_ext/evaluate_office_fusion.py", "--joint", "--mode", "depth",
            "--model", str(model), "--task-file", str(task), "--out", str(report),
            "--trace-dir", str(attempt / "traces"), "--seed", "1", "--headless", "--enable_cameras",
        ]
        cases = (None,) if role == "dynamic" else range(count)
        for index in cases:
            extra = [] if index is None else ["--fixed-task-index", str(index)]
            if index is not None and index > 0:
                extra.append("--append")
            log = attempt / ("dynamic.log" if index is None else f"case_{index}.log")
            self.execute([*command, *extra], log)
            expected = count if index is None else index + 1
            if not report.is_file() or _read_json(report).get("task_count") != expected:
                raise RuntimeError(f"Joint evaluation did not complete its assigned cases; see {log}")
        return self._bind_report(report, task, checkpoint)

    def _bind_report(self, report, task, checkpoint):
        summary = read_joint_validation_report(report, task, checkpoint)["summary"]
        details = {"report": report.relative_to(self.directory).as_posix(), "sha256": sha256_file(report), "summary": summary}
        role = task.stem.removesuffix("_validation")
        print(
            f"JOINT_VALIDATION stage={checkpoint['stage']} step={checkpoint['step']} role={role} "
            f"success={summary['success_count']}/{ROLE_COUNTS[role]} collision={summary['collision_count']} "
            f"timeout={summary['timeout_count']} report={report}",
            flush=True,
        )
        return details

    def _validate_segment(self, segment, record, candidates):
        results = []
        for step in planned_checkpoints(segment):
            model, checkpoint = candidates[step]
            step_evidence = record["evaluations"].setdefault(str(step), {})
            passed = {}
            for role, count in ROLE_COUNTS.items():
                directory = self._segment_directory(segment) / "evals" / f"step_{step}" / role
                step_evidence[role] = self._evaluate_role(directory, role, model, checkpoint, step_evidence.get(role))
                self._save()
                summary = step_evidence[role]["summary"]
                passed[role] = (summary["success_count"], summary["collision_count"], summary["timeout_count"]) == (count, 0, 0)
            results.append(CheckpointResult(
                segment.stage, step, checkpoint["policy_sha256"], passed["dynamic"], passed["v1"], passed["composite"]
            ))
        return results

    def _verify_release(self, model):
        index = 1
        while (self.directory / f"release_attempt_{index}.log").exists():
            index += 1
        self.execute(
            [self.lab_python, "-m", "office_nav.checks.check_fusion_model_release", "--mode", "depth", "--model", str(model)],
            self.directory / f"release_attempt_{index}.log",
        )

    def run(self):
        stage = STAGES[0]
        parent = None
        history = []
        stage_evidence = {}
        for index, start in enumerate(SEGMENT_BOUNDARIES[:-1]):
            segment = segment_for(stage, start)
            record = self._segment_record(index, segment)
            candidates = self._train_segment(segment, record, parent)
            history.extend(self._validate_segment(segment, record, candidates))
            stage_evidence.update(record["evaluations"])
            parent = candidates[segment.target_steps]
            decision = decide_segment(segment, tuple(item.step for item in history), tuple(history))
            if record["decision"] not in {None, decision}:
                raise ValueError("Persisted joint segment decision differs from the fixed validation")
            record["decision"] = decision
            self._save()
            print(f"JOINT_SEGMENT_DECISION stage={stage} step={segment.target_steps} decision={decision}", flush=True)
            if decision in {"release", "budget_exhausted"}:
                if len(self.state["segments"]) != index + 1:
                    raise ValueError("Joint run has segments after a terminal decision")
                if decision == "release":
                    acceptance = {
                        str(item.step): stage_evidence[str(item.step)] for item in history[-3:]
                    }
                    published = publish_joint_release(
                        self.directory, *parent, acceptance, decision=decision, verify=self._verify_release,
                    )
                    self.state.update(status="released", release=published.relative_to(self.directory).as_posix())
                else:
                    if (self.directory / "release").exists():
                        raise ValueError("Budget-exhausted joint run contains an unexpected release")
                    self.state["status"] = decision
                self.state.update(final_steps=segment.target_steps)
                self._save()
                print(f"JOINT_RUN_DONE status={self.state['status']} step={segment.target_steps}", flush=True)
                return self.state["status"]
            if decision == "advance":
                stage = STAGES[STAGES.index(stage) + 1]
                history.clear()
                stage_evidence.clear()
        raise RuntimeError("Joint run reached the budget without a terminal decision")


def _dry_run():
    segments = [segment_for("a", start) for start in SEGMENT_BOUNDARIES[:-1]]
    print(json.dumps({
        "checkpoints": [
            {"start_steps": s.start_steps, "target_steps": s.target_steps, "steps": planned_checkpoints(s)}
            for s in segments
        ],
        "sample_weights_dynamic_v1_c1": JOINT_STAGE_WEIGHTS,
        "rollout_size": ROLLOUT_SIZE,
        "ppo_parameters": PPO_PARAMETERS,
    }, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=REPO / "runs/fusion/joint_depth_s1")
    parser.add_argument("--lab-python", type=Path, default=Path("/home/admin/isaacsim/python.sh"))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    root = joint_run_root(args.run_dir, REPO)
    if args.dry_run:
        _dry_run()
        return

    import fcntl

    lab = args.lab_python.resolve(strict=True)
    if not lab.is_file() or not os.access(lab, os.X_OK):
        raise ValueError(f"Expected an executable Lab Python launcher: {lab}")
    if subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"], cwd=REPO, text=True):
        raise ValueError("Joint training requires committed tracked files")
    code_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"A joint worker already holds this run directory: {root}") from error
        JointRun(root, lab, code_commit=code_commit, lock_fd=lock.fileno()).run()


if __name__ == "__main__":
    main()
