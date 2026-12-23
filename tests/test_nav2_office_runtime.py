import math

import pytest

from rgbd_stage.nav2_office_runtime import classify_terminal, twist_to_wheels


def test_twist_to_wheels_matches_differential_drive():
    left, right = twist_to_wheels(0.2, 0.0, radius=0.0335, track=0.0934)

    assert left == pytest.approx(0.2 / 0.0335)
    assert right == pytest.approx(0.2 / 0.0335)


def test_twist_to_wheels_uses_opposite_signs_for_in_place_turn():
    left, right = twist_to_wheels(0.0, 1.0, radius=0.0335, track=0.0934)

    assert left == pytest.approx(-0.0934 / (2 * 0.0335))
    assert right == pytest.approx(0.0934 / (2 * 0.0335))
    assert math.copysign(1, left) != math.copysign(1, right)


def test_classify_terminal_prioritizes_collision_and_strict_success():
    assert classify_terminal(collision=True, strict_success=True, nav2_status=4, timed_out=True) == "collision"
    assert classify_terminal(collision=False, strict_success=True, nav2_status=4, timed_out=False) == "success"
    assert classify_terminal(collision=False, strict_success=False, nav2_status=4, timed_out=True) == "timeout"
    assert classify_terminal(collision=False, strict_success=False, nav2_status=4, timed_out=False) == "nav2_only"
    assert classify_terminal(collision=False, strict_success=False, nav2_status=6, timed_out=False) == "nav2_failed"
