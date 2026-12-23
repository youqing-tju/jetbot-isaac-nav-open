import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from office_nav.fusion import joint_curriculum as curriculum
from office_nav.fusion import release


class FakeWorkers:
    def __init__(self, root, *, pass_gates, interrupt_train=False, interrupt_eval=False):
        self.root = root
        self.pass_gates = pass_gates
        self.interrupt_train = interrupt_train
        self.interrupt_eval = interrupt_eval
        self.train_calls = []
        self.eval_calls = []
        self.release_checks = 0

    def __call__(self, cmd, log):
        if "isaaclab_ext/train_office_fusion.py" in cmd:
            self.train(cmd)
        elif "isaaclab_ext/evaluate_office_fusion.py" in cmd:
            self.evaluate(cmd)
        else:
            self.check_release(cmd)

    def train(self, args):
        def value(flag):
            return args[args.index(flag) + 1]

        stage = value("--joint-stage")
        start = int(value("--joint-segment-start"))
        segment = curriculum.segment_for(stage, start)
        current = 0
        parent = None
        parent_file = None
        if "--resume" in args:
            parent_file = Path(value("--resume"))
            parent = release.read_joint_checkpoint(parent_file)
            current = parent["step"]
        self.train_calls.append((stage, start, current, segment.target_steps))
        path = Path(value("--out"))
        path.mkdir(parents=True)
        state = json.loads((self.root / "joint_run.json").read_text())
        target = 537_600 if self.interrupt_train else segment.target_steps
        for step in curriculum.planned_checkpoints(segment):
            if not current < step <= target:
                continue
            checkpoint = path / "checkpoints" / str(step)
            checkpoint.mkdir(parents=True)
            model = checkpoint / f"checkpoint_{step}_steps.zip"
            model.write_bytes(str(step).encode())
            info = {
                "schema_version": 1, "mode": "depth", "stage": stage, "segment_start": start,
                "segment_target": segment.target_steps, "initial_steps": current, "step": step,
                "parent_model": str(parent_file) if parent else None,
                "parent_weight_sha256": parent["weight_sha256"] if parent else None,
                "policy_sha256": f"{step:064x}", "weight_sha256": release.sha256_file(model),
                "n_updates": step // curriculum.ROLLOUT_SIZE * 2,
                **state["contract"], **state["train_files"][stage],
            }
            release.write_json_atomic(checkpoint / "checkpoint.json", info)
        evidence = path / "evidence"
        evidence.mkdir()
        rows = []
        for step in range(current + curriculum.ROLLOUT_SIZE, target + 1, curriculum.ROLLOUT_SIZE):
            counts = {"dynamic": 0, "v1": 0, "composite": 0}
            rows.append(json.dumps({
                "stage": stage, "model_steps": step, "started": counts, "completed": counts,
                "transitions": {**counts, "dynamic": curriculum.ROLLOUT_SIZE},
            }))
        (evidence / "rollouts.jsonl").write_text("\n".join(rows) + "\n", encoding="utf-8")
        if self.interrupt_train:
            self.interrupt_train = False
            raise subprocess.CalledProcessError(4, args)
        release.write_json_atomic(path / "segment_complete.json", {
            "step": target, "weight_sha256": info["weight_sha256"], "n_updates": info["n_updates"],
        })

    def evaluate(self, args):
        task = Path(args[args.index("--task-file") + 1])
        model = Path(args[args.index("--model") + 1])
        output = Path(args[args.index("--out") + 1])
        step = int(model.parent.name)
        role = task.stem.removesuffix("_validation")
        self.eval_calls.append((step, role))
        if role == "v1" and self.interrupt_eval:
            self.interrupt_eval = False
            raise subprocess.CalledProcessError(2, args)
        target = 7 if role == "dynamic" else 3
        count = target if role == "dynamic" else int(args[args.index("--fixed-task-index") + 1]) + 1
        success = count if self.pass_gates else 0
        release.write_json_atomic(output, {
            "task_count": count,
            "summary": {"success_count": success, "collision_count": count - success, "timeout_count": 0},
        })

    def check_release(self, args):
        self.release_checks += 1
        path = Path(args[args.index("--model") + 1])
        release.write_json_atomic(path.parent / "release_check.json", {
            "status": "PASS", "mode": "depth", "weight_sha256": release.sha256_file(path),
            "wheel_rad_s": [0.4, -0.5], "depth_gradients_nonzero": {"cnn": True, "gru": True},
            "short_training": False, "formal_training_completed": True,
        })


class JointRunTest(unittest.TestCase):
    def _runner(self, root, workers):
        from office_nav.fusion import run_joint_depth

        check = patch.object(
            run_joint_depth, "read_joint_validation_report",
            lambda path, task_file, checkpoint: json.loads(path.read_text(encoding="utf-8")),
        )
        self.addCleanup(check.stop)
        check.start()
        return run_joint_depth.JointRun(root, Path("/fake/lab_python"), code_commit="a" * 40, execute=workers)

    def test_recover_partial_training_and_evaluation_then_stop_at_budget(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            workers = FakeWorkers(root, pass_gates=False, interrupt_train=True, interrupt_eval=True)
            with self.assertRaises(subprocess.CalledProcessError):
                self._runner(root, workers).run()
            with self.assertRaises(subprocess.CalledProcessError):
                self._runner(root, workers).run()
            run = self._runner(root, workers)
            self.assertEqual(run.run(), "budget_exhausted")
            self.assertEqual(workers.train_calls[:2], [("a", 0, 0, 999_936), ("a", 0, 537_600, 999_936)])
            self.assertEqual(workers.train_calls[-1][3], 3_150_336)
            self.assertEqual(workers.eval_calls.count((107_520, "dynamic")), 1)
            history = json.loads((root / "joint_run.json").read_text())
            self.assertEqual(len(history["segments"][0]["checkpoints"]), 10)
            self.assertFalse((root / "release" / "best.zip").exists())

    def test_reject_modified_committed_checkpoint_before_continuing(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            workers = FakeWorkers(root, pass_gates=False, interrupt_train=True)
            with self.assertRaises(subprocess.CalledProcessError):
                self._runner(root, workers).run()
            next(root.glob("stage_a/*/attempt_*/checkpoints/537600/*.zip")).write_bytes(b"changed")
            with self.assertRaises(ValueError):
                self._runner(root, workers).run()
            self.assertEqual(len(workers.train_calls), 1)

    def test_publish_only_stage_c_endpoint_and_verify_preserved_bytes_on_restart(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            workers = FakeWorkers(root, pass_gates=True)
            self.assertEqual(self._runner(root, workers).run(), "released")
            self.assertEqual([call[0] for call in workers.train_calls], ["a", "b", "c"])
            model = root / "release/best.zip"
            self.assertEqual(model.read_bytes(), b"2075136")
            self.assertEqual(workers.release_checks, 1)
            self.assertEqual(self._runner(root, workers).run(), "released")
            self.assertEqual(workers.release_checks, 1)
            model.write_bytes(b"corrupt")
            with self.assertRaises(ValueError):
                self._runner(root, workers).run()
