"""Four-frame depth history for deployment and offline inference."""

from __future__ import annotations

import numpy as np

from .contract import FusionConfig
from .preprocess import prepare_depth


class DepthHistory:
    def __init__(self, num_envs: int, cfg: FusionConfig = FusionConfig()):
        self.cfg = cfg
        self._history = np.zeros(
            (num_envs, cfg.lidar_history, 2, cfg.image_height, cfg.image_width),
            dtype=np.float32,
        )
        self._history[:, :, 0] = 1.0
        self._initialized = np.zeros(num_envs, dtype=bool)

    def _ids(self, env_ids) -> np.ndarray:
        if env_ids is None:
            return np.arange(self._history.shape[0], dtype=np.int64)
        return np.asarray(env_ids, dtype=np.int64).reshape(-1)

    def _frames(self, depth: np.ndarray, ids: np.ndarray) -> np.ndarray:
        distance, mask = prepare_depth(depth, self.cfg)
        if distance.ndim == 3:
            distance = distance[None, ...]
            mask = mask[None, ...]
        frames = np.concatenate([distance, mask], axis=1)
        if frames.shape[0] == 1 and len(ids) > 1:
            frames = np.repeat(frames, len(ids), axis=0)
        expected = (len(ids), 2, self.cfg.image_height, self.cfg.image_width)
        if frames.shape != expected:
            raise ValueError("Depth history frame shape does not match environment IDs")
        return frames

    def reset(self, first_depth: np.ndarray, env_ids=None) -> None:
        ids = self._ids(env_ids)
        frames = self._frames(first_depth, ids)
        self._history[ids] = frames[:, None, ...]
        self._initialized[ids] = True

    def append(self, depth: np.ndarray, env_ids=None) -> None:
        ids = self._ids(env_ids)
        frames = self._frames(depth, ids)
        for row, env_id in enumerate(ids):
            if self._initialized[env_id]:
                self._history[env_id, :-1] = self._history[env_id, 1:]
                self._history[env_id, -1] = frames[row]
            else:
                self._history[env_id] = frames[row]
                self._initialized[env_id] = True

    def observation(self) -> np.ndarray:
        return self._history
