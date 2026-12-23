"""Matched lidar-only and temporal-depth feature extractors for SB3."""

import torch
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from torch import nn


def _cnn(channels, output_features):
    return nn.Sequential(
        nn.Conv2d(channels, 16, kernel_size=5, stride=2, padding=1),
        nn.ReLU(),
        nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
        nn.ReLU(),
        nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
        nn.ReLU(),
        nn.AdaptiveAvgPool2d((4, 5)),
        nn.Flatten(),
        nn.Linear(64 * 4 * 5, output_features),
        nn.ReLU(),
    )


class FusionFeatureExtractor(BaseFeaturesExtractor):
    def __init__(self, observation_space, mode="depth", features_dim=256):
        if mode not in {"lidar", "depth"}:
            raise ValueError(f"Unsupported feature mode: {mode}")
        super().__init__(observation_space, features_dim)
        self.mode = mode
        self.lidar_encoder = nn.Sequential(
            nn.Flatten(), nn.Linear(4 * 360, 256), nn.ReLU(), nn.Linear(256, 128), nn.ReLU()
        )
        state_size = observation_space.spaces["state"].shape[0]
        self.state_encoder = nn.Sequential(nn.Linear(state_size, 32), nn.ReLU())
        if mode == "depth":
            self.depth_temporal = TemporalDepthEncoder()
            combined = 64 + 128 + 32
        else:
            combined = 128 + 32
        self.output = nn.Sequential(nn.Linear(combined, features_dim), nn.ReLU())

    def forward(self, observations):
        features = [
            self.lidar_encoder(observations["lidar_history"].float()),
            self.state_encoder(observations["state"].float()),
        ]
        if self.mode == "depth":
            features.append(self.depth_temporal(observations["depth_history"].float()))
        return self.output(torch.cat(features, dim=1))


def adapt_goal_state_parameters(parent, target):
    """Migrate the legacy nine-feature policy to the typed-goal contract."""
    if parent.keys() != target.keys():
        raise ValueError("Parent policy has a different parameter structure")
    migrated = {}
    for name, value in parent.items():
        destination = target[name]
        if value.shape == destination.shape:
            migrated[name] = value
        elif name.endswith("state_encoder.0.weight") and value.shape == (32, 9) and destination.shape == (32, 10):
            expanded = torch.zeros_like(destination)
            expanded[:, :9] = value
            migrated[name] = expanded
        else:
            raise ValueError(f"Incompatible parent parameter {name}")
    return migrated


class TemporalDepthEncoder(nn.Module):
    output_features = 64

    def __init__(self, frames=4):
        super().__init__()
        self.frames = frames
        self.cnn = _cnn(2, self.output_features)
        self.gru = nn.GRU(
            input_size=self.output_features * 2,
            hidden_size=self.output_features,
            num_layers=1,
            batch_first=True,
        )

    def forward(self, depth_history):
        if depth_history.ndim != 5 or depth_history.shape[1:3] != (self.frames, 2):
            raise ValueError("Expected depth history with shape [N,4,2,H,W]")
        batch, frames, channels, height, width = depth_history.shape
        shared = self.cnn(
            depth_history.reshape(batch * frames, channels, height, width)
        ).reshape(batch, frames, self.output_features)
        delta = torch.zeros_like(shared)
        delta[:, 1:] = shared[:, 1:] - shared[:, :-1]
        _, hidden = self.gru(torch.cat([shared, delta], dim=-1))
        return hidden[-1]
