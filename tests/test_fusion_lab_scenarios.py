import math

import pytest


def test_lab_slots_only_sample_their_installed_layout():
    torch = pytest.importorskip("torch")
    from office_nav.fusion.lab_scenarios import LabScenarios
    from office_nav.fusion.randomized_tasks import generate_bank

    bank = generate_bank("train", seed=517, per_family=4)
    runtime = LabScenarios(bank, 6, seed=9, device="cpu")
    slots = torch.arange(6)
    for _ in range(5):
        choices = runtime.choose(slots)
        assert [bank["tasks"][i]["layout_id"] for i in choices.tolist()] == runtime.slot_layouts
    assert set(runtime.slot_layouts) == set(bank["layouts"])
    first_choices = tuple(runtime.choose(slots).tolist())
    assert runtime.choose(slots[[1, 4]], fixed=first_choices).tolist() == [
        first_choices[1], first_choices[4],
    ]


def test_cart_replays_registered_motion_and_static_distance_obeys_walls():
    torch = pytest.importorskip("torch")
    from office_nav.fusion.lab_scenarios import LabScenarios

    task = {
        "layout_id": "divider", "family": "cart", "sample_weight": 1,
        "start_xy": [0.6,0.8], "goal_xy": [3.4,0.8], "goal_yaw_deg": 0,
        "reference_xy": [[0.6,0.8],[1,3.3],[3,3.3],[3.4,0.8]],
        "cart": {"park_xy": [0.7,2.8], "block_xy": [1.2,2.8], "exit_xy": [0.8,2.8],
                 "enter_s": 1, "block_s": 2, "leave_s": 3, "clear_s": 4},
    }
    bank = {"tasks": [task], "layouts": {"divider": {"bounds": [0,0,4,4], "boxes": [[1.9,0,2.1,3]]}}}
    runtime = LabScenarios(bank, 1, seed=9, device="cpu")
    ids = torch.zeros(1, dtype=torch.long)
    for current, expected in ((0.0, 0.7), (1.5, 0.95), (2.5, 1.2), (3.5, 1.0), (4.1, 0.8)):
        assert runtime.cart_position(ids, torch.tensor([current]))[0,0].item() == pytest.approx(expected)
    distance = runtime.distance(ids, torch.tensor([task["start_xy"]])).item()
    assert distance > 1.7 * math.dist(task["start_xy"], task["goal_xy"])


def test_layout_slot_counts_follow_the_bank_weights():
    pytest.importorskip("torch")
    from office_nav.fusion.lab_scenarios import LabScenarios
    from office_nav.fusion.randomized_tasks import generate_bank

    bank = generate_bank("train", seed=517, per_family=4)
    dominant = next(iter(bank["layouts"]))
    for task in bank["tasks"]:
        task["sample_weight"] = 50 if task["layout_id"] == dominant else 1
    runtime = LabScenarios(bank, 64, seed=9, device="cpu")
    assert runtime.slot_layouts.count(dominant) >= 48
    assert set(runtime.slot_layouts) == set(bank["layouts"])
