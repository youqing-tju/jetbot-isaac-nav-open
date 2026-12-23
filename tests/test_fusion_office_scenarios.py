import pytest


def test_cart_metadata_reaches_parked_state_on_the_same_clock():
    from office_nav.fusion.office_scenarios import office_cart_timeline

    motion = office_cart_timeline({
        "park_xy": [-2.8, -7.5], "block_xy": [-3.5, -7.5], "body_size_xyz": [.62,.42,.96],
        "yaw_deg": 90, "enter_s": 1, "speed_mps": .28, "hold_s": 4.5,
    })
    assert motion["block_s"] == pytest.approx(3.5)
    assert motion["leave_s"] == pytest.approx(8.0)
    assert motion["clear_s"] == pytest.approx(10.5)
    assert motion["exit_xy"] == motion["park_xy"]


def test_course_gate_requires_crossing_inside_the_aisle():
    from office_nav.fusion.office_scenarios import crosses_gate

    gate = {"axis": 1, "plane": -4.6, "direction": 1, "lateral": [-3.9, -2.7]}
    assert crosses_gate((-3.4,-4.71),(-3.3,-4.5),gate)
    assert not crosses_gate((-2.4,-4.71),(-2.3,-4.5),gate)
    assert not crosses_gate((-3.3,-4.5),(-3.4,-4.71),gate)


def test_legacy_cart_waits_for_the_entry_and_approach_crossings():
    from office_nav.fusion.office_scenarios import TriggeredOfficeCart

    motion = {
        "park_xy": (1.77, -10.83), "block_xy": (.86, -10.83), "exit_xy": (.04, -10.83),
        "speed_mps": .7, "withdraw_delay_s": 4.,
        "enter_gate": {"axis": 1, "plane": -12.45, "direction": 1, "lateral": (.56, 1.1)},
        "withdraw_gate": {"axis": 1, "plane": -11.7, "direction": 1, "lateral": (.56, 1.1)},
    }
    cart = TriggeredOfficeCart(motion)
    cart.observe(0., (1.3, -12.6))
    cart.observe(1., (1.3, -12.3))
    assert cart.phase(1.) == "parked"
    assert cart.enter_s is None

    cart.observe(2., (.86, -12.6))
    cart.observe(3., (.86, -12.3))
    assert cart.enter_s == pytest.approx(2.5)
    assert cart.position(3.) == pytest.approx((1.42, -10.83))
    assert cart.position(4.) == pytest.approx((.86, -10.83))
    assert cart.clear_s is None

    cart.observe(5., (.86, -11.5))
    assert cart.withdraw_s == pytest.approx(8.5)
    assert cart.phase(8.) == "block"
    assert cart.phase(9.) == "withdraw"
    assert cart.position(9.) == pytest.approx((.51, -10.83))
    assert cart.clear_s == pytest.approx(8.5 + .82 / .7)
    assert cart.phase(10.) == "cleared"
    assert cart.position(10.) == pytest.approx((.04, -10.83))
