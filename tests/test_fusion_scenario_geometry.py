import math

import numpy as np


def test_wall_separates_start_and_goal():
    from office_nav.fusion.scenario_geometry import build_grid, find_route

    grid = build_grid((0, 0, 3, 3), [(1.4, 0, 1.6, 3)], clearance_m=0.15)
    assert find_route(grid, (0.5, 1), (2.5, 1)) is None
    assert find_route(grid, (-0.01, 1), (0.5, 1)) is None


def test_route_around_wall_preserves_clearance_and_endpoints():
    from office_nav.fusion.scenario_geometry import build_grid, find_route, segment_clear

    grid = build_grid((0, 0, 4, 4), [(1.9, 0, 2.1, 2.9)], clearance_m=0.15)
    start, goal = (1.01, 1.05), (3.02, 1.05)
    route = find_route(grid, start, goal)

    assert route[0] == start and route[-1] == goal
    assert sum(math.dist(a, b) for a, b in zip(route, route[1:])) > 4
    assert all(segment_clear(grid, a, b) for a, b in zip(route, route[1:]))


def test_shifted_box_exchanges_the_only_feasible_side():
    from office_nav.fusion.scenario_geometry import build_grid, passable_sides

    bounds = (0, 0, 1.12, 3.5)
    start, goal = (0.56, 0.35), (0.56, 3.15)
    left_box = (0.08, 1.52, 0.60, 1.83)
    right_box = (0.52, 1.52, 1.04, 1.83)
    for box, side in ((left_box, "right"), (right_box, "left")):
        grid = build_grid(bounds, [box], clearance_m=0.15)
        assert passable_sides(grid, start, goal, box, travel_axis=1) == (side,)
        assert passable_sides(grid, goal, start, box, travel_axis=1) == (
            {"left": "right", "right": "left"}[side],
        )
        assert np.count_nonzero(~grid.occ) > 0
