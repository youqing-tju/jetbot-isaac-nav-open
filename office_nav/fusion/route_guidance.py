"""Batched map-frame lookahead shared by Lab and Office."""

from __future__ import annotations

import math

import torch


LONG_ROUTE_MIN_M = 10.


class RouteGuide:
    def __init__(self, paths, final_yaws, *, device):
        if len(paths) != len(final_yaws) or not paths or any(len(path) < 2 for path in paths):
            raise ValueError("Each route needs two or more nodes and one final yaw")
        count = max(map(len, paths))
        padded = [list(path) + [path[-1]] * (count - len(path)) for path in paths]
        points = torch.tensor(padded, device=device, dtype=torch.float32)
        self.start = points[:, :-1]
        self.delta = points[:, 1:] - self.start
        self.length = torch.linalg.vector_norm(self.delta, dim=-1)
        direction = self.delta / self.length.clamp_min(1e-6)[..., None]
        adjacent = (direction[:, :-1] * direction[:, 1:]).sum(dim=-1)
        self.turns = ((adjacent < math.cos(math.pi / 8)) & (self.length[:, :-1] > 1e-6)
                      & (self.length[:, 1:] > 1e-6))
        self.end_s = self.length.cumsum(dim=1)
        self.start_s = self.end_s - self.length
        self.goal = points[:, -1]
        self.final_yaw = torch.as_tensor(final_yaws, device=device, dtype=torch.float32)

    def select(self, ids, xy, progress, final, *, lookahead=0.60):
        """Project within a bounded progress window and latch the final pose."""
        starts, delta, length = self.start[ids], self.delta[ids], self.length[ids]
        start_s, end_s = self.start_s[ids], self.end_s[ids]
        total = end_s[:, -1]
        low = torch.maximum(start_s, (progress - 0.22)[:, None])
        high = torch.minimum(end_s, (progress + 0.80)[:, None])
        denominator = length.clamp_min(1e-6)
        tangent = delta / denominator[..., None]
        projection_s = start_s + ((xy[:, None] - starts) * tangent).sum(dim=-1)
        clipped_s = torch.minimum(torch.maximum(projection_s, low), high)
        projections = starts + tangent * (clipped_s - start_s)[..., None]
        error = ((projections - xy[:, None]) ** 2).sum(dim=-1)
        error = error.masked_fill((high < low) | (length <= 1e-6), float("inf"))
        selected = error.argmin(dim=1, keepdim=True)
        candidate = clipped_s.gather(1, selected).squeeze(1)
        progress = torch.maximum(progress, candidate).clamp_min(0)
        remaining = total - progress
        arrived_at_end = (remaining <= 0.36) & (torch.linalg.vector_norm(self.goal[ids] - xy, dim=-1) <= 0.45)
        final = final | arrived_at_end

        long_route = total >= LONG_ROUTE_MIN_M
        nominal_target_s = torch.minimum(progress + lookahead, total)
        turns_in_view = end_s[:, :-1]
        near_turn = (self.turns[ids] & (turns_in_view >= (progress - lookahead)[:, None])
                     & (turns_in_view <= nominal_target_s[:, None])).any(dim=1)
        cross_track = error.gather(1, selected).squeeze(1).sqrt()
        # Close lateral error before looking past the bend into the next segment.
        recovery_fraction = ((cross_track - .08) / .12).clamp(0., 1.)
        recovery_lookahead = lookahead * (1. - recovery_fraction)
        target_s = torch.minimum(progress + recovery_lookahead, total)
        target_s = torch.where(long_route & near_turn, target_s, nominal_target_s)
        segment_id = ((end_s < target_s[:, None] - 1e-6) & (length > 1e-6)).sum(dim=1)
        row = torch.arange(len(ids), device=ids.device)
        offset = (target_s - start_s[row, segment_id]).clamp_min(0)
        direction = tangent[row, segment_id]
        target = starts[row, segment_id] + offset[:, None] * direction
        yaw = torch.atan2(direction[:, 1], direction[:, 0])
        # Long routes need cross-track recovery throughout the approach.
        approach = target - xy
        approach_yaw = torch.atan2(approach[:, 1], approach[:, 0])
        use_approach = long_route | near_turn | (target_s >= total)
        yaw = torch.where(use_approach, approach_yaw, yaw)
        target = torch.where(final[:, None], self.goal[ids], target)
        yaw = torch.where(final, self.final_yaw[ids], yaw)
        return target, yaw, final, progress
