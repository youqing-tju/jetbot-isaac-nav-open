"""Learned cart-yield correction for the guided phase of the fusion policy."""

from copy import copy

import torch
from torch import nn

from .phase_policy import GoalPhaseFeatures, GoalPhaseHead, GoalPhasePolicy


class CartYieldFeatures(GoalPhaseFeatures):
    def __init__(self, observation_space, mode="depth", features_dim=256):
        super().__init__(observation_space, mode, features_dim)
        self.correction_size = 128 + (64 if mode == "depth" else 0) + 10
        self._features_dim += self.correction_size

    def fuse_phases(self, sensors, state):
        base = super().fuse_phases(sensors, state)
        return torch.cat((base, sensors, state.float()), dim=1)


class CartYieldHead(GoalPhaseHead):
    def __init__(self, features_dim, net_arch, activation, action_dim, correction_size):
        super().__init__(features_dim, net_arch, activation, action_dim)
        self.base_size = 2 * features_dim + 1
        self.correction = nn.Sequential(
            nn.Linear(correction_size, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(),
            nn.Linear(64, 1 + action_dim),
        )
        self.register_buffer("activation_logit", torch.tensor(0.))

    def _split(self, features):
        return super()._split(features[:, :self.base_size])

    def route_mean(self, features):
        return super().forward_actor(features)

    def corrections(self, sensor_and_state):
        prediction = self.correction(sensor_and_state)
        return prediction[:, :1], prediction[:, 1:].tanh()

    def forward_actor(self, features):
        base = self.route_mean(features)
        risk, action = self.corrections(features[:, self.base_size:])
        weight = (risk - self.activation_logit).clamp(0., 1.)
        is_final = features[:, self.base_size - 1:self.base_size].bool()
        return torch.where(is_final | (weight == 0), base, torch.lerp(base, action, weight))


class CartYieldPolicy(GoalPhasePolicy):
    yield_head = CartYieldHead

    def _build_mlp_extractor(self):
        extractor = self.features_extractor
        self.mlp_extractor = self.yield_head(
            extractor.phase_features_dim, self.net_arch, self.activation_fn,
            self.action_space.shape[0], extractor.correction_size,
        )


class CartSpeedYieldHead(CartYieldHead):
    """Let the learned yield correction slow the selected wheel trajectory."""

    def forward_actor(self, features):
        base = self.route_mean(features)
        risk, action = self.corrections(features[:, self.base_size:])
        weight = (risk - self.activation_logit).clamp(0., 1.)
        is_final = features[:, self.base_size - 1:self.base_size].bool()
        wheels = base.clamp(-1., 1.)
        forward = wheels.mean(dim=1, keepdim=True)
        learned = action.mean(dim=1, keepdim=True).clamp_min(0.)
        speed = torch.lerp(forward, torch.minimum(forward, learned), weight)
        scale = (speed / forward.clamp_min(1e-6)).clamp(0., 1.)
        braking = (forward > 0) & (scale < 1) & (weight > 0)
        return torch.where(is_final | ~braking, base, scale * wheels)


class CartSpeedYieldPolicy(CartYieldPolicy):
    yield_head = CartSpeedYieldHead


def restrict_yield_to_speed(model):
    """Keep the trained perception and turn the yield residual into a speed limit."""
    if type(model.policy) is not CartYieldPolicy or model.action_space.shape != (2,):
        raise ValueError("Speed-only cart yielding requires a two-wheel cart policy")
    changed = copy(model)
    changed.policy_class = CartSpeedYieldPolicy
    changed.policy = CartSpeedYieldPolicy(
        model.observation_space, model.action_space, model.lr_schedule, **model.policy_kwargs,
    ).to(model.device)
    changed.policy.load_state_dict(model.policy.state_dict())
    return changed



def add_cart_correction(model, *, range_only=False, motion_grid=False):
    if type(model.policy) is not GoalPhasePolicy:
        raise ValueError("Cart fine-tuning requires the assembled baseline")
    changed = copy(model)
    changed.policy_class = CartYieldPolicy
    extractor = CartRangeFeatures if range_only else CartYieldFeatures
    if motion_grid:
        extractor = CartMotionFeatures
    changed.policy_kwargs = dict(model.policy_kwargs, features_extractor_class=extractor)
    changed.policy = CartYieldPolicy(
        model.observation_space, model.action_space, model.lr_schedule, **changed.policy_kwargs,
    ).to(model.device)
    absent, surplus = changed.policy.load_state_dict(model.policy.state_dict(), strict=False)
    if surplus or not absent or any(
        not (name.startswith("mlp_extractor.correction.") or name == "mlp_extractor.activation_logit")
        for name in absent
    ):
        raise ValueError("Could not preserve the complete base policy")
    return changed


def cart_range_features(lidar_history, state):
    """Represent nearby sensor returns by forward distance in seven lateral strips."""
    angles = torch.arange(360, device=lidar_history.device, dtype=lidar_history.dtype) * (torch.pi / 180) - torch.pi
    meters = lidar_history * 12.0
    forward = meters * angles.cos()
    lateral = meters * angles.sin()
    traveled = forward.clamp(0., 1.6) / 1.6
    bands = (-.72, -.44, -.26, -.14, .14, .26, .44, .72)
    strips = [
        torch.where((forward > .03) & (lateral >= a) & (lateral < b), traveled, 1.).amin(dim=-1)
        for a, b in zip(bands, bands[1:])
    ]
    return torch.cat((torch.stack(strips, dim=-1).flatten(1), state[:, 1:3], state[:, 5:9]), dim=1)


class CartRangeFeatures(GoalPhaseFeatures):
    correction_size = 34

    def __init__(self, observation_space, mode="depth", features_dim=256):
        super().__init__(observation_space, mode, features_dim)
        self._features_dim += self.correction_size

    def forward(self, observations):
        base = super().forward(observations)
        nearby = cart_range_features(observations["lidar_history"], observations["state"])
        return torch.cat((base, nearby), dim=1)


def cart_motion_features(lidar_history, state):
    """Keep near-field occupancy after compensating approximate ego motion."""
    frames = lidar_history.shape[1]
    dtype, device = lidar_history.dtype, lidar_history.device
    dt = (torch.arange(frames, dtype=dtype, device=device) - (frames - 1)).view(1, frames, 1) * .1
    angle = torch.arange(360, dtype=dtype, device=device).view(1, 1, -1) * (torch.pi / 180) - torch.pi
    left = state[:, 5:6] * .268
    right = state[:, 6:7] * .268
    dx = ((left + right) * .5).unsqueeze(1) * dt
    yaw = ((right - left) / .0934).unsqueeze(1) * dt
    distance = lidar_history * 12.
    forward = dx * (yaw * .5).cos() + distance * (angle + yaw).cos()
    lateral = dx * (yaw * .5).sin() + distance * (angle + yaw).sin()
    row = ((forward - .10) / .20).floor().long()
    col = ((lateral + .80) / .20).floor().long()
    inside = (row >= 0) & (row < 8) & (col >= 0) & (col < 8)
    index = torch.where(inside, row * 8 + col, 64)
    histogram = distance.new_zeros((*distance.shape[:2], 65))
    histogram.scatter_add_(-1, index, inside.to(dtype))
    pooled = histogram[..., :64].clamp(0., 7.).flatten(1) / 7.
    return torch.cat((cart_range_features(lidar_history, state), pooled), dim=1)


class CartMotionFeatures(CartRangeFeatures):
    correction_size = 34 + 4 * 64

    def forward(self, observations):
        base = GoalPhaseFeatures.forward(self, observations)
        return torch.cat((base, cart_motion_features(observations["lidar_history"], observations["state"])), dim=1)
