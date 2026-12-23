import unittest
from dataclasses import replace


class JointCurriculumTest(unittest.TestCase):
    def test_segments_and_checkpoint_schedule(self):
        from office_nav.fusion import joint_curriculum as curriculum

        first = curriculum.segment_for("a", 0)
        self.assertEqual(first.target_steps, 999_936)
        self.assertEqual(
            curriculum.planned_checkpoints(first),
            (*range(107_520, 999_936, 107_520), 999_936),
        )
        second = curriculum.segment_for("b", 999_936)
        self.assertEqual(curriculum.planned_checkpoints(second), tuple(range(1_107_456, 1_537_537, 107_520)))
        self.assertEqual(curriculum.segment_for("c", 2_612_736).target_steps, 3_150_336)
        for stage, start in (("c", 3_150_336), ("b", 0), ("c", 999_936), ("a", 107_520), ("a", 1)):
            with self.subTest(stage=stage, start=start), self.assertRaises(ValueError):
                curriculum.segment_for(stage, start)

    def test_training_parent_matches_attempt_or_previous_segment(self):
        from office_nav.fusion import joint_curriculum as curriculum

        target = curriculum.segment_for("b", 999_936)
        inside = {"stage": "b", "segment_start": 999_936, "segment_target": 1_537_536, "step": 1_107_456}
        prev = {"stage": "a", "segment_start": 0, "segment_target": 999_936, "step": 999_936}
        self.assertEqual(curriculum.validate_segment_parent(target, inside), 1_107_456)
        self.assertEqual(curriculum.validate_segment_parent(target, prev), 999_936)
        for parent in (None, dict(inside, stage="a"), dict(inside, step=1_107_455), dict(prev, stage="c")):
            with self.subTest(parent=parent), self.assertRaises(ValueError):
                curriculum.validate_segment_parent(target, parent)

    def test_stage_gate_uses_the_last_three_consecutive_distinct_policies(self):
        from office_nav.fusion import joint_curriculum as c

        segment = c.segment_for("b", 999_936)
        steps = c.planned_checkpoints(segment)
        results = tuple(c.CheckpointResult("b", step, f"{i + 1:064x}", True, True, False)
                        for i, step in enumerate(steps))
        self.assertEqual(c.decide_segment(segment, steps, results), "advance")
        self.assertEqual(c.decide_segment(segment, steps, (*results[:-1], replace(results[-1], v1_ok=False))), "extend")
        self.assertEqual(
            c.decide_segment(segment, steps, (*results[:-1], replace(results[-1], policy_sha256=results[-2].policy_sha256))),
            "extend",
        )
        for corrupted in (results[:-1], (*results[:-1], results[-2]), (*results[:-1], replace(results[-1], stage="a"))):
            with self.subTest(corrupted=corrupted), self.assertRaises(ValueError):
                c.decide_segment(segment, steps, corrupted)
        with self.assertRaises(ValueError):
            c.decide_segment(segment, steps[-3:], results[-3:])

    def test_budget_end_allows_release_only_at_qualifying_stage_c_endpoint(self):
        from office_nav.fusion import joint_curriculum as c

        for stage, expected in (("a", "budget_exhausted"), ("b", "budget_exhausted"), ("c", "release")):
            segment = c.segment_for(stage, 2_612_736)
            steps = c.planned_checkpoints(segment)
            results = tuple(c.CheckpointResult(stage, step, f"{i + 1:064x}", True, True, True)
                            for i, step in enumerate(steps))
            self.assertEqual(c.decide_segment(segment, steps, results), expected)
            results = (*results[:-1], replace(results[-1], composite_ok=False))
            self.assertEqual(c.decide_segment(segment, steps, results), "budget_exhausted")
