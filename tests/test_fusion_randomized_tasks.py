import json

import pytest


def test_seed_replays_all_task_types_and_varies_start_goal():
    from office_nav.fusion.randomized_tasks import FAMILIES, generate_bank

    bank = generate_bank("train", seed=517, per_family=4)
    replay = generate_bank("train", seed=517, per_family=4)
    assert json.dumps(bank, sort_keys=True) == json.dumps(replay, sort_keys=True)
    for family in FAMILIES:
        tasks = [task for task in bank["tasks"] if task["family"] == family]
        poses = {(tuple(task["start_xy"]), tuple(task["goal_xy"])) for task in tasks}
        assert len(tasks) == len(poses) == 4
        assert all(task["reference_xy"][0] == task["start_xy"] for task in tasks)
        assert all(task["reference_xy"][-1] == task["goal_xy"] for task in tasks)


def test_splits_have_independent_layouts_and_train_loader_checks_roles(tmp_path):
    from office_nav.fusion.randomized_tasks import (
        check_split_isolation, generate_bank, read_bank, write_bank,
    )

    banks = [generate_bank(role, seed=77, per_family=2) for role in ("train", "validation", "test")]
    check_split_isolation(*banks)
    path = tmp_path / "validation.json"
    write_bank(path, banks[1])
    assert read_bank(path, expected_split="validation") == banks[1]
    with pytest.raises(ValueError, match="split"):
        read_bank(path, expected_split="train")
    banks[1]["tasks"][0]["route_family"] = banks[0]["tasks"][0]["route_family"]
    with pytest.raises(ValueError, match="route family"):
        check_split_isolation(*banks)


def test_random_obstacles_preserve_a_feasible_path_and_valid_cart_timing():
    from office_nav.fusion.randomized_tasks import generate_bank

    bank = generate_bank("train", seed=117, per_family=5)
    for task in bank["tasks"]:
        if task["family"] == "combined":
            assert task["cart"] and task["obstacle"]
            assert task["cart_box_separation_m"] >= 0.80
        if task["cart"]:
            cart = task["cart"]
            assert 0 <= cart["enter_s"] < cart["block_s"] <= cart["leave_s"] < cart["clear_s"]
            assert cart["clear_s"] < task["max_steps"] * 0.1
        assert task["open_route_xy"][0] == task["start_xy"]
        assert task["open_route_xy"][-1] == task["goal_xy"]
