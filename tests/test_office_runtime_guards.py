"""Regression tests for the three pre-recording runtime safety fixes."""
import math
from types import SimpleNamespace
import unittest

import numpy as np

from office_nav.evaluation.scoring import score_attempt
from office_nav.policies.input_guard import input_fault, resample_scan


def _scan(ranges):
    return SimpleNamespace(
        header=SimpleNamespace(frame_id='lidar_link'),
        angle_min=-math.pi,
        angle_increment=math.pi/180,
        ranges=ranges,
    )


class ScoreGuardTest(unittest.TestCase):
    def test_fault_reason_is_not_overwritten_by_geometry(self):
        for reason in ('sensor_lost', 'wall_timeout'):
            with self.subTest(reason=reason):
                scored = score_attempt(
                    termination_reason=reason, distance=.19, contacts=[],
                    unclassified=[], contact_reporting=True, truth_age_s=0.,
                )
                self.assertFalse(scored['success'])
                self.assertEqual(scored['reason'], reason)
                self.assertTrue(scored['reached_0_2'])

    def test_stale_truth_cannot_pass(self):
        scored = score_attempt(
            termination_reason='success', distance=.19, contacts=[],
            unclassified=[], contact_reporting=True, truth_age_s=1.01,
        )
        self.assertFalse(scored['success'])
        self.assertEqual(scored['reason'], 'truth_stale')

    def test_fresh_normal_arrival_passes(self):
        scored = score_attempt(
            termination_reason='success', distance=.199, contacts=[],
            unclassified=[], contact_reporting=True, truth_age_s=.2,
        )
        self.assertTrue(scored['success'])
        self.assertEqual(scored['reason'], 'success')


class InputGuardTest(unittest.TestCase):
    def test_stale_odom_source_is_rejected_then_fresh_source_recovers(self):
        common = dict(
            clock_wall=20., odom_wall=20., scan_wall=20.,
            scan_stamp=20., invalid_inputs=(),
        )
        stale = input_fault(20., 20., odom_stamp=1., **common)
        self.assertEqual(stale, 'odom_source_stale')
        fresh = input_fault(20., 20., odom_stamp=20., **common)
        self.assertIsNone(fresh)

    def test_empty_scan_is_invalid_but_complete_no_echo_is_valid(self):
        with self.assertRaisesRegex(ValueError, 'scan_empty_or_incomplete'):
            resample_scan(_scan([]))
        data = resample_scan(_scan([float('inf')]*360))
        self.assertEqual(data.shape, (360,))
        self.assertTrue(np.isinf(data).all())

    def test_incomplete_scan_is_rejected(self):
        with self.assertRaisesRegex(ValueError, 'scan_empty_or_incomplete'):
            resample_scan(_scan([2.]*180))


if __name__ == '__main__':
    unittest.main()
