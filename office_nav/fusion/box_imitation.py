"""Privileged route follower for generating low-box demonstrations in training."""

import numpy as np

from .contract import ActionContract
from .preprocess import encode_state
from .stop_imitation import stop_reference_action


def needs_box_recovery(clearance_m, reference, student):
    """Choose when to begin a reference correction during training capture."""
    wheel_gap = np.abs(reference - np.clip(student, -1., 1.)).max(axis=1)
    return (clearance_m <= .30) | ((clearance_m <= .65) & (wheel_gap >= .08))


def needs_wall_turn_recovery(clearance_m, state, action, contract=ActionContract()):
    """Select fast, off-heading approaches to a wall in guided navigation."""
    bearing = np.arctan2(state[:, 1], state[:, 2])
    forward = np.clip(action, -1., 1.).mean(axis=1) * contract.wheel_radius_m * contract.max_wheel_rad_s
    return ((clearance_m > .08) & (clearance_m <= .90) & (np.abs(bearing) >= .60)
            & (forward >= .17) & (state[:, 9] == 0))


def waypoint_wheel_action(xy, heading, target, contract=ActionContract()):
    delta = target - xy
    distance = np.linalg.norm(delta, axis=1)
    bearing = np.arctan2(delta[:, 1], delta[:, 0]) - heading
    turn = np.arctan2(np.sin(bearing), np.cos(bearing))
    forward = (1.5 * distance).clip(.045, .16) * np.cos(turn).clip(0., 1.) ** 2
    lateral = (2.8 * turn).clip(-1., 1.) * contract.wheel_track_m / 2.
    scale = contract.wheel_radius_m * contract.max_wheel_rad_s
    return (np.stack((forward - lateral, forward + lateral), axis=1) / scale).astype(np.float32), distance


class BoxPathReference:
    def __init__(self, paths, goal_yaws, contract=ActionContract()):
        self.end = np.asarray([len(path) - 1 for path in paths])
        self.slots = np.arange(len(paths))
        self.waypoint = np.ones(len(paths), dtype=int)
        max_points = int(self.end.max() + 1)
        self.points = np.asarray([list(path) + [path[-1]] * (max_points - len(path)) for path in paths])
        self.goal_yaws = np.asarray(goal_yaws)
        self.contract = contract

    def actions(self, xy, heading):
        waypoint_distance = np.linalg.norm(self.points[self.slots, self.waypoint] - xy, axis=1)
        self.waypoint += (self.waypoint < self.end) & (waypoint_distance <= .04)
        target = self.points[self.slots, self.waypoint]
        actions, distance = waypoint_wheel_action(xy, heading, target, self.contract)

        near_end = (self.waypoint == self.end) & (distance < .14)
        if near_end.any():
            zeros = np.zeros((int(near_end.sum()), 2), dtype=np.float32)
            state = encode_state(target[near_end], xy[near_end], heading[near_end], self.goal_yaws[near_end],
                                 zeros, zeros, action=self.contract, goal_is_final=True)
            actions[near_end] = stop_reference_action(state, self.contract, minimum_turn=.26)
        return actions
