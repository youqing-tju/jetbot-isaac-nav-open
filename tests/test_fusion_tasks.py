import shutil
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np

import office_nav.fusion.tasks as task_utils
from office_nav.fusion.tasks import (
    CART_CYCLE_S,
    load_tasks,
    localize_task,
    sample_phase,
    sequential_task_indices,
)


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "office_nav/configs/fusion"


class FusionTaskTest(unittest.TestCase):
    def test_joint_stage_weights(self):
        roles = ("dynamic", "v1", "composite")
        ratios = ((0.50, 0.40, 0.10), (0.45, 0.35, 0.20), (0.40, 0.30, 0.30))
        with tempfile.TemporaryDirectory() as directory:
            config = Path(directory)
            originals = []
            for role in roles:
                train = shutil.copyfile(CONFIG / f"{role}_train.json", config / f"{role}_train.json")
                originals.append(load_tasks(train))
                shutil.copyfile(CONFIG / f"{role}_validation.json", config / f"{role}_validation.json")
            writer = getattr(task_utils, "write_joint_train_configs", None)
            self.assertTrue(callable(writer))
            paths = writer(config)
            self.assertEqual([p.name for p in paths], [f"joint_stage_{s}_train.json" for s in "abc"])
            for path, weights in zip(paths, ratios, strict=True):
                tasks = load_tasks(path, expected_split="train")
                self.assertEqual(len(tasks), 27)
                for index, (original, weight) in enumerate(zip(originals, weights, strict=True)):
                    group = tasks[index * 9 : (index + 1) * 9]
                    self.assertAlmostEqual(sum(task.sample_weight for task in group), weight)
                    for before, after in zip(original, group, strict=True):
                        self.assertEqual(before, replace(after, sample_weight=before.sample_weight))
                        self.assertAlmostEqual(after.sample_weight / weight, before.sample_weight / sum(t.sample_weight for t in original))
            first = [p.read_bytes() for p in paths]
            self.assertEqual([p.read_bytes() for p in writer(config)], first)

    def test_v1_mix_has_expected_groups_and_weights(self):
        train = load_tasks(CONFIG / "v1_mix_train.json")
        self.assertEqual(len(train), 27)
        groups = {
            "dynamic": [t for t in train if t.family in {"T0", "T1", "T2"}],
            "v1": [t for t in train if t.family == "V1"],
            "composite": [t for t in train if t.family == "C1"],
        }
        self.assertEqual([len(groups[k]) for k in groups], [9, 9, 9])
        self.assertEqual(sum(t.sample_weight for t in groups["dynamic"]), 18.0)
        self.assertEqual(sum(t.sample_weight for t in groups["v1"]), 9.0)
        self.assertEqual(sum(t.sample_weight for t in groups["composite"]), 9.0)
        self.assertTrue(all(t.cart_mode == "timeline" for t in groups["composite"]))

    def test_composite_obstacle_stays_after_cart_lane_and_below_lidar(self):
        self.assertTrue(callable(getattr(task_utils, "sample_obstacle", None)))
        task = next(
            t for t in load_tasks(CONFIG / "composite_train.json") if t.family == "C1"
        )
        rng = np.random.default_rng(7)
        for _ in range(200):
            obstacle = task_utils.sample_obstacle(task, rng)
            self.assertGreater(obstacle["center"][1], -10.56)
            self.assertLess(obstacle["center"][2] + obstacle["size"][2] / 2, 0.20)
            self.assertTrue(all(value > 0 for value in obstacle["size"]))

    def test_source_task_split_and_goal_headings(self):
        groups = [load_tasks(CONFIG / f"{name}.json") for name in ("train", "validation", "test")]
        self.assertEqual([len(group) for group in groups], [9, 3, 3])
        ids = [{task.id for task in group} for group in groups]
        self.assertFalse(ids[0] & ids[1] or ids[0] & ids[2] or ids[1] & ids[2])
        for task in groups[0] + groups[1] + groups[2]:
            self.assertEqual(task.map_mode, "B")
            self.assertGreater(task.max_steps, 0)
            if task.family in {"T1", "T2"}:
                self.assertAlmostEqual(task.goal_yaw_deg, 90.0)

    def test_v1_obstacle_is_below_lidar_and_test_is_disjoint(self):
        train = load_tasks(CONFIG / "v1_train.json")
        validation = load_tasks(CONFIG / "v1_validation.json")
        test = load_tasks(CONFIG / "v1_test.json")
        self.assertTrue(
            all(task.obstacle["size"][2] < 0.20 for task in train + validation + test)
        )
        self.assertTrue(
            all(
                task.obstacle["center"][2] + task.obstacle["size"][2] / 2 < 0.20
                for task in train + validation + test
            )
        )
        ids = [{task.id for task in group} for group in (train, validation, test)]
        self.assertFalse(ids[0] & ids[1] or ids[0] & ids[2] or ids[1] & ids[2])

    def test_r1_is_a_separate_reverse_task_family(self):
        train = load_tasks(CONFIG / "r1_train.json")
        validation = load_tasks(CONFIG / "r1_validation.json")
        test = load_tasks(CONFIG / "r1_test.json")
        self.assertTrue(all(task.family == "R1" for task in train + validation + test))
        self.assertTrue(all(task.map_mode == "B" for task in train + validation + test))
        ids = [{task.id for task in group} for group in (train, validation, test)]
        self.assertFalse(ids[0] & ids[1] or ids[0] & ids[2] or ids[1] & ids[2])

    def test_dynamic_phase_sampling_and_frozen_splits(self):
        train = load_tasks(CONFIG / "dynamic_train.json")
        rng = np.random.default_rng(3)
        for task in train:
            if task.family == "T1":
                seconds = sample_phase(task, rng) * CART_CYCLE_S
                self.assertGreaterEqual(seconds, 12.557)
                self.assertLessEqual(seconds, 15.557)
            elif task.family == "T2":
                seconds = sample_phase(task, rng) * CART_CYCLE_S
                self.assertGreaterEqual(seconds, 4.557)
                self.assertLessEqual(seconds, 12.557)
        validation = load_tasks(CONFIG / "dynamic_validation.json")
        test = load_tasks(CONFIG / "dynamic_test.json")
        self.assertFalse({task.id for task in validation} & {task.id for task in test})
        self.assertTrue(all(task.phase_range is None for task in validation + test))
        self.assertTrue(all(task.phase_strata is None for task in validation + test))
        self.assertEqual(
            [sum(task.family in {"T1", "T2"} for task in group) for group in (validation, test)],
            [6, 6],
        )

    def test_t2_sampling_covers_all_three_time_strata(self):
        task = next(task for task in load_tasks(CONFIG / "dynamic_train.json") if task.family == "T2")
        rng = np.random.default_rng(11)
        sampled_seconds = np.array([sample_phase(task, rng) * CART_CYCLE_S for _ in range(300)])
        edges = np.linspace(4.557, 12.557, 4)
        counts = np.histogram(sampled_seconds, bins=edges)[0]
        self.assertTrue((counts > 50).all(), counts)

    def test_sequential_task_indices_cover_each_task_once(self):
        self.assertEqual(sequential_task_indices(0, 7, 7), list(range(7)))
        self.assertEqual(sequential_task_indices(7, 7, 7), list(range(7)))
        self.assertEqual(sequential_task_indices(5, 4, 7), [5, 6, 0, 1])

    def test_localized_training_task_samples_dynamic_phase(self):
        task = next(
            task for task in load_tasks(CONFIG / "dynamic_train.json") if task.family == "T1"
        )
        localized = localize_task(task, rng=np.random.default_rng(3))
        seconds = localized["phase"] * CART_CYCLE_S
        self.assertGreaterEqual(seconds, 12.557)
        self.assertLessEqual(seconds, 15.557)
        self.assertNotEqual(localized["phase"], task.phase)


if __name__ == "__main__":
    unittest.main()
