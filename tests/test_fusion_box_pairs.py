import numpy as np

from office_nav.fusion.randomized_tasks import BOUNDS, CLEARANCE, check_split_isolation
from office_nav.fusion.scenario_geometry import build_grid, segment_clear


def test_box_pairs_change_the_clear_side_while_sharing_the_static_route():
    from office_nav.fusion.box_pairs import generate_box_pair_bank

    bank = generate_box_pair_bank("train", seed=6130, per_layout=2)
    assert bank == generate_box_pair_bank("train", seed=6130, per_layout=2)
    assert len(bank["tasks"]) == 24
    for first in range(0, 24, 4):
        routes = bank["tasks"][first:first + 4]
        assert {(route["pass_side"], route["variant"]) for route in routes} == {
            (-1, 0), (-1, 1), (1, 0), (1, 1),
        }
        base = routes[0]
        assert all(route["pair_id"] == base["pair_id"] for route in routes)
        for key in ("reference_xy", "start_yaw_deg", "goal_yaw_deg", "decision_xy"):
            assert all(route[key] == base[key] for route in routes)
        walls = bank["layouts"][base["layout_id"]]["boxes"]
        for route in routes:
            open_route = route["open_route_xy"]
            encounter = np.array(route["encounter_xy"])
            lateral = np.array(route["left_unit_xy"])
            center = np.array(route["obstacle"]["center"][:2])
            size = np.array(route["obstacle"]["size"][:2])
            box = [*(center - size / 2), *(center + size / 2)]
            active = build_grid(BOUNDS, [*walls, box], clearance_m=CLEARANCE, resolution=.08)
            assert not segment_clear(active, route["start_xy"], route["goal_xy"])
            assert open_route[1] == route["decision_xy"]
            assert np.dot(center - encounter, lateral) * route["pass_side"] < 0
            assert np.dot(np.array(open_route[2]) - encounter, lateral) * route["pass_side"] > 0
            assert all(segment_clear(active, a, b) for a, b in zip(open_route, open_route[1:]))


def test_box_diagnostics_include_empty_aisles_on_disjoint_layouts():
    from office_nav.fusion.box_pairs import generate_box_pair_bank

    training = generate_box_pair_bank("train", seed=6130, per_layout=1)
    diagnostic = generate_box_pair_bank("validation", seed=6131, per_layout=1)
    check_split_isolation(training, diagnostic)
    assert len(diagnostic["tasks"]) == 6
    for first in range(0, 6, 3):
        left, right, empty = diagnostic["tasks"][first:first + 3]
        assert (left["pass_side"], right["pass_side"], empty["pass_side"]) == (1, -1, 0)
        assert empty["obstacle"] is None
        assert left["pair_id"] == right["pair_id"] == empty["pair_id"]
        assert left["reference_xy"] == right["reference_xy"] == empty["reference_xy"]


def test_box_replay_arms_balance_sides_and_reuse_the_same_routes():
    from office_nav.fusion.box_pairs import pick_replay_arms

    rows = []
    for pair in range(3):
        for side in (1, -1):
            for variant in (0, 1):
                rows.append({"pair_id": str(pair), "layout_id": "lab", "pass_side": side,
                             "variant": variant, "task_id": f"{pair}/{side}/{variant}",
                             "accepted": pair > 0 or side == 1,
                             "phase_ticks": {"turn": [1, 2], "pass": [3, 4]}})
    arms = pick_replay_arms(rows, per_layout=2, phase_counts={"turn": 2, "pass": 1})
    assert {row["pair_id"] for row in arms["same-side"]} == {"1", "2"}
    assert {row["pair_id"] for row in arms["swap-side"]} == {"1", "2"}
    for label, arm in arms.items():
        assert sum(row["pass_side"] == 1 for row in arm) == 2
        assert sum(row["pass_side"] == -1 for row in arm) == 2
        for pair in {"1", "2"}:
            choice = [row for row in arm if row["pair_id"] == pair]
            assert {row["variant"] for row in choice} == {0, 1}
            assert len({row["pass_side"] for row in choice}) == (1 if label == "same-side" else 2)
