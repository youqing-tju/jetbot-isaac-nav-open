import gymnasium as gym
import numpy as np
import torch


def fusion_observation_space():
    return gym.spaces.Dict(
        {
            "depth_history": gym.spaces.Box(
                0.0, 1.0, (4, 2, 120, 160), dtype=np.float32
            ),
            "lidar_history": gym.spaces.Box(0.0, 1.0, (4, 360), dtype=np.float32),
            "state": gym.spaces.Box(-1.0, 1.0, (9,), dtype=np.float32),
        }
    )


def make_fusion_observation(batch_size=2):
    generator = torch.Generator().manual_seed(7)
    return {
        "depth_history": torch.rand(
            (batch_size, 4, 2, 120, 160), generator=generator
        ),
        "lidar_history": torch.rand((batch_size, 4, 360), generator=generator),
        "state": torch.rand((batch_size, 9), generator=generator) * 2 - 1,
    }
