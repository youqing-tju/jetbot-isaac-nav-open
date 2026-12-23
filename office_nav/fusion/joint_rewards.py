"""Vectorized risk and safe passage for the joint avoidance environment."""

import torch

from .rewards import RewardWeights
from .tasks import JOINT_TRAIN_FAMILIES


PASS_MARGIN_M = 0.03
PASS_REWARD = 5.0


def risk_penalty(clearance, previous, eligible, previous_valid, *, step_dt, max_forward_mps,
                 weight=RewardWeights().risk, range_m=RewardWeights().risk_range_m):
    """Use the strongest penalty of the valid, approaching obstacles in each environment."""
    valid = eligible & previous_valid & torch.isfinite(clearance) & torch.isfinite(previous)
    current = torch.where(valid, clearance, range_m)
    previous = torch.where(valid, previous, range_m)
    risk = ((range_m - current) / range_m).clamp(0.0, 1.0)
    approaching = ((previous - current) / (step_dt * max_forward_mps)).clamp(0.0, 1.0)
    return (-weight * risk * approaching).amin(dim=-1)


def crossed_for_pass(previous, current, threshold, eligible, passed, collision):
    """Return new collision-free crossings for the cart and box independently."""
    return eligible & ~passed & (previous < threshold) & (current >= threshold) & ~collision[:, None]


def box_pass_projection(start, goal, center, size):
    """Project the far side of the AABB onto the direction from start to goal."""
    direction = goal - start
    axis = direction / torch.linalg.vector_norm(direction, dim=-1, keepdim=True).clamp_min(1e-12)
    far_edge = ((center - start) * axis + axis.abs() * size / 2).sum(dim=-1)
    return axis, far_edge


class JointRolloutCounts:
    """Accumulate starts, terminal transitions and all transitions by task group."""

    def __init__(self, device):
        self._counts = torch.zeros((3, len(JOINT_TRAIN_FAMILIES)), dtype=torch.long, device=device)

    def record_starts(self, groups):
        self._counts[0].scatter_add_(0, groups, torch.ones_like(groups))

    def record_transitions(self, groups, done):
        self._counts[1].scatter_add_(0, groups, done.long())
        self._counts[2].scatter_add_(0, groups, torch.ones_like(groups))

    def pop(self):
        counts = {
            name: dict(zip(JOINT_TRAIN_FAMILIES, cells, strict=True))
            for name, cells in zip(("started", "completed", "transitions"), self._counts.tolist(), strict=True)
        }
        self._counts.zero_()
        return counts
