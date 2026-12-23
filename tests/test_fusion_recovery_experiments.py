import copy
import math

import pytest
import torch

import office_nav.fusion.rewards as rewards
from office_nav.fusion.randomized_tasks import generate_bank


def _recovery():
    from office_nav.fusion import recovery_experiments

    return recovery_experiments


def test_terminal_braking_penalizes_only_speed_excess_at_final_pose():
    penalty = getattr(rewards, "terminal_speed_penalty", None)
    assert callable(penalty), "The randomized terminal speed reward is required"
    distance = torch.tensor([.02, .02, .02, .40, .02, .02])
    heading = torch.tensor([0., 0., 0., 0., 0., math.radians(25)])
    linear = torch.tensor([.149, .008, .149, .149, .0, .0])
    angular = torch.tensor([.0, .018, .0, .0, .5, .5])
    final = torch.tensor([True, True, False, True, True, True])
    moderate = penalty(distance, heading, linear, angular, final, weight=.2)
    strong = penalty(distance, heading, linear, angular, final, weight=.6)
    assert moderate[0] < 0 and moderate[4] < 0
    assert moderate[[1, 2, 3, 5]].tolist() == [0., 0., 0., 0.]
    torch.testing.assert_close(strong, moderate * 3)


def test_waiting_oversampling_preserves_stop_share_and_case_geometry():
    from office_nav.fusion.waiting_tasks import add_waiting_tasks

    original = add_waiting_tasks(generate_bank("train", seed=17, per_family=3), seed=91, count=8)
    reference = copy.deepcopy(original)
    weighted = _recovery().reweight_waiting(original, fraction=.25)
    assert original == reference
    rows = weighted["tasks"]
    total = sum(row["sample_weight"] for row in rows)
    waiting = sum(row["sample_weight"] for row in rows if row.get("requires_clearance_window"))
    stop = sum(row["sample_weight"] for row in rows if row["family"] == "stop")
    assert waiting / total == pytest.approx(.25)
    expected_stop = sum(row["sample_weight"] for row in original["tasks"] if row["family"] == "stop")
    assert stop == pytest.approx(expected_stop)
    for before, after in zip(original["tasks"], rows, strict=True):
        assert {**after, "sample_weight": before["sample_weight"]} == before


def test_near_stop_development_has_three_balanced_bands():
    base = generate_bank("validation", seed=192, per_family=10)
    bank = _recovery().near_stop_bank(base, seed=19, per_band=8)
    rows = bank["tasks"]
    assert len({row["id"] for row in rows}) == 24
    assert {row["family"] for row in rows} == {"stop"}
    assert bank["split"] == "validation"
    for band, lower, upper in (("in_pose", .006, .028), ("near", .04, .12), ("approach", .12, .40)):
        group = [row for row in rows if row["recovery_band"] == band]
        assert len(group) == 8
        assert all(lower <= math.dist(row["start_xy"], row["goal_xy"]) <= upper for row in group)
        assert all(row["reference_xy"] == [row["start_xy"], row["goal_xy"]] for row in group)


def test_stationary_heading_bank_keeps_position_valid_and_balances_yaw_directions():
    base = generate_bank("train", seed=322, per_family=25)
    bank = _recovery().stationary_heading_bank(base, seed=83, per_layout=8)
    assert len(bank["tasks"]) == 8 * len(base["layouts"])
    for layout in base["layouts"]:
        group = [task for task in bank["tasks"] if task["layout_id"] == layout]
        errors = [task["goal_yaw_deg"] - task["start_yaw_deg"] for task in group]
        assert sum(error > 0 for error in errors) == sum(error < 0 for error in errors) == 4
        assert all(2.5 <= abs(error) <= 12. for error in errors)
        for task in group:
            assert .014 <= math.dist(task["start_xy"], task["goal_xy"]) <= .029
            assert task["reference_xy"] == task["open_route_xy"] == [task["start_xy"], task["goal_xy"]]
            assert task["cart"] is None and task["obstacle"] is None
    with pytest.raises(ValueError, match="training"):
        _recovery().stationary_heading_bank({**base, "split": "validation"}, seed=83, per_layout=8)


def test_waiting_development_pairs_only_change_cart_timing():
    base = generate_bank("validation", seed=77, per_family=2)
    bank = _recovery().waiting_development_bank(base, seed=51, count=3)
    assert len(bank["tasks"]) == 6
    for moving, clear in zip(bank["tasks"][::2], bank["tasks"][1::2], strict=True):
        assert moving["start_xy"] == clear["start_xy"]
        assert moving["goal_xy"] == clear["goal_xy"]
        assert moving["reference_xy"] == clear["reference_xy"]
        assert moving["recovery_wait"] == "wait"
        assert clear["recovery_wait"] == "clear"
        assert clear["cart"]["park_xy"] == clear["cart"]["block_xy"] == clear["cart"]["exit_xy"]
        assert clear["cart"]["clear_s"] == 0.
