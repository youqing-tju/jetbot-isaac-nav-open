"""Translate geometric Office review examples into explicit replay tasks."""

from __future__ import annotations

import math


def office_cart_timeline(cart):
    park, block = cart["park_xy"], cart["block_xy"]
    travel = math.dist(park, block) / cart["speed_mps"]
    enter = cart["enter_s"]
    return {
        "park_xy": park, "block_xy": block, "exit_xy": park,
        "size": cart["body_size_xyz"], "yaw_deg": cart["yaw_deg"],
        "enter_s": enter, "block_s": enter + travel,
        "leave_s": enter + travel + cart["hold_s"], "clear_s": enter + 2 * travel + cart["hold_s"],
    }


def _northbound(plane, lateral):
    return {"axis": 1, "plane": plane, "direction": 1, "lateral": list(lateral)}


def gate_fraction(previous, current, gate):
    """Return where a forward, in-band crossing falls within one control step."""
    axis = gate["axis"]
    plane = gate["plane"]
    direction = gate["direction"]
    if (previous[axis] - plane) * direction >= 0 or (current[axis] - plane) * direction < 0:
        return None
    fraction = (plane - previous[axis]) / (current[axis] - previous[axis])
    lateral = previous[1 - axis] + fraction * (current[1 - axis] - previous[1 - axis])
    return fraction if gate["lateral"][0] <= lateral <= gate["lateral"][1] else None


def crosses_gate(previous, current, gate):
    return gate_fraction(previous, current, gate) is not None


class TriggeredOfficeCart:
    """Legacy single crossing with entry and withdrawal triggered by robot poses."""

    def __init__(self, motion):
        self.park = motion["park_xy"]
        self.block = motion["block_xy"]
        self.exit = motion["exit_xy"]
        speed = motion["speed_mps"]
        self.delay = motion["withdraw_delay_s"]
        if not math.isfinite(speed) or speed <= 0 or not math.isfinite(self.delay) or self.delay < 0:
            raise ValueError("Invalid triggered Office cart speed or delay")
        self.entry_duration = math.dist(self.park, self.block) / speed
        self.exit_duration = math.dist(self.block, self.exit) / speed
        self.entry_gate = motion["enter_gate"]
        self.withdraw_gate = motion["withdraw_gate"]
        self.enter_s = self.approach_s = self.previous = None

    @property
    def block_s(self):
        return None if self.enter_s is None else self.enter_s + self.entry_duration

    @property
    def withdraw_s(self):
        if self.approach_s is None:
            return None
        return max(self.block_s, self.approach_s) + self.delay

    @property
    def clear_s(self):
        withdraw = self.withdraw_s
        return None if withdraw is None else withdraw + self.exit_duration

    def observe(self, now, xy):
        if self.previous is not None:
            then, previous_xy = self.previous
            if self.enter_s is None:
                fraction = gate_fraction(previous_xy, xy, self.entry_gate)
                if fraction is not None:
                    self.enter_s = then + fraction * (now - then)
            if self.enter_s is not None and self.approach_s is None:
                fraction = gate_fraction(previous_xy, xy, self.withdraw_gate)
                if fraction is not None:
                    self.approach_s = then + fraction * (now - then)
        self.previous = (now, tuple(xy))

    def phase(self, now):
        if self.enter_s is None or now < self.enter_s:
            return "parked"
        if now < self.block_s:
            return "enter"
        if self.withdraw_s is None or now < self.withdraw_s:
            return "block"
        return "withdraw" if now < self.clear_s else "cleared"

    def position(self, now):
        phase = self.phase(now)
        if phase == "enter":
            a, b = self.park, self.block
            fraction = (now - self.enter_s) / self.entry_duration
        elif phase == "withdraw":
            a, b = self.block, self.exit
            fraction = (now - self.withdraw_s) / self.exit_duration
        else:
            return list({"parked": self.park, "block": self.block, "cleared": self.exit}[phase])
        return [start + fraction * (end - start) for start, end in zip(a, b, strict=True)]


def review_tasks(report):
    if report["status"] != "geometric_review_examples":
        raise ValueError("Expected the geometry-verified Office examples")
    long_route = report["long_route"]
    first, second = long_route["static_reference_xy"][:2]
    start_yaw = math.degrees(math.atan2(second[1] - first[1], second[0] - first[0]))
    long_box = long_route["box"]
    motion = office_cart_timeline(long_route["cart"])
    radius = report["assumed_robot_radius_m"]
    long = {
        "id": long_route["id"], "family": "combined",
        "start_xy": long_route["start_xy"], "start_yaw_deg": start_yaw,
        "goal_xy": long_route["goal_xy"], "goal_yaw_deg": long_route["goal_yaw_deg"],
        "reference_xy": long_route["static_reference_xy"], "max_steps": 2400,
        "obstacle": long_box, "cart": motion,
        "gates": {
            "cart": _northbound(long_route["cart"]["swept_xy_bounds"][3] + radius, (-3.9, -2.52)),
            "box": _northbound(long_box["xy_bounds"][3] + radius, (-3.9, -2.52)),
        },
    }
    pair = report["box_pair"]
    common = {
        **{field: pair[field] for field in ("start_xy", "start_yaw_deg", "goal_xy", "goal_yaw_deg")},
        "reference_xy": pair["static_reference_xy"], "max_steps": 550, "cart": None,
    }
    variants = []
    for box in pair["variants"]:
        lateral = pair["local_corridor_bounds"][::2]
        variants.append({
            **common, "id": f"OFFICE-REVIEW-BOX-{box['allowed_side'].upper()}", "family": "box",
            "obstacle": box, "expected_side": box["allowed_side"],
            "gates": {"box": _northbound(box["xy_bounds"][3] + radius, lateral)},
        })
    empty = {**common, "id": "OFFICE-REVIEW-BOX-EMPTY", "family": "stop", "obstacle": None, "gates": {}}
    return [long, *variants, empty]
