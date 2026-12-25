"""Unit tests for rl/metrics.py."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "rl"))

from metrics import EpisodeResult, aggregate  # noqa: E402


def ep(success=True, collided=False, path=5.0, dur=10.0, shortest=4.0, clearance=0.3, jerks=None):
    return EpisodeResult(
        success=success, collided=collided, path_length=path, duration=dur,
        shortest_path=shortest, min_clearance=clearance, angular_jerks=jerks or [],
    )


class TestAggregate(unittest.TestCase):
    def test_all_success(self):
        m = aggregate([ep() for _ in range(4)])
        self.assertEqual(m["success_rate"], 1.0)
        self.assertEqual(m["collision_rate"], 0.0)
        self.assertAlmostEqual(m["avg_path_length"], 5.0)
        self.assertAlmostEqual(m["avg_duration"], 10.0)

    def test_mixed_outcomes(self):
        m = aggregate([ep(), ep(success=False, collided=True)])
        self.assertEqual(m["success_rate"], 0.5)
        self.assertEqual(m["collision_rate"], 0.5)

    def test_spl_penalizes_detour(self):
        straight = ep(path=4.0, shortest=4.0)     # SPL contribution 1.0
        detour = ep(path=8.0, shortest=4.0)       # SPL contribution 0.5
        m = aggregate([straight, detour])
        self.assertAlmostEqual(m["spl"], 0.75)

    def test_spl_zero_on_failure(self):
        m = aggregate([ep(success=False, path=4.0, shortest=4.0)])
        self.assertEqual(m["spl"], 0.0)

    def test_smoothness_only_successful(self):
        m = aggregate([
            ep(jerks=[0.1, 0.3]),
            ep(success=False, jerks=[100.0]),
        ])
        self.assertAlmostEqual(m["smoothness"], 0.2)

    def test_empty_raises(self):
        with self.assertRaises(ValueError):
            aggregate([])


if __name__ == "__main__":
    unittest.main()
