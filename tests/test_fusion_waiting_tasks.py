from office_nav.fusion.randomized_tasks import check_split_isolation, generate_bank
from office_nav.fusion.scenario_geometry import build_grid, find_route


def test_parked_cart_opens_the_route_but_dwelling_cart_blocks_it():
    from office_nav.fusion.waiting_tasks import add_waiting_tasks, cart_box

    base = generate_bank("train", seed=17, per_family=2)
    extended = add_waiting_tasks(base, seed=91, count=8)
    assert len(base["tasks"]) == 10
    waits = [task for task in extended["tasks"] if task.get("requires_clearance_window")]
    assert len(waits) == 8
    assert len({tuple(task["start_xy"]) for task in waits}) == 8
    for task in waits:
        layout = extended["layouts"][task["layout_id"]]
        motion = task["cart"]
        parked = cart_box(motion["park_xy"], motion["size"])
        stopped = cart_box(motion["block_xy"], motion["size"])
        bounds, walls = layout["bounds"], layout["boxes"]
        assert find_route(build_grid(bounds, [*walls, parked], clearance_m=.17),
                          task["start_xy"], task["goal_xy"])
        assert find_route(build_grid(bounds, [*walls, stopped], clearance_m=.12),
                          task["start_xy"], task["goal_xy"]) is None


def test_waiting_layouts_are_held_out_by_role():
    from office_nav.fusion.waiting_tasks import add_waiting_tasks

    suites = [
        add_waiting_tasks(generate_bank(role, seed=7, per_family=1), seed=12, count=3)
        for role in ("train", "validation", "test")
    ]
    check_split_isolation(*suites)
    geometry = [suite["layouts"][suite["tasks"][-1]["layout_id"]]["boxes"] for suite in suites]
    assert len({str(boxes) for boxes in geometry}) == 3
