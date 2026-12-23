"""NumPy observation preprocessing shared with deployment."""

from __future__ import annotations

import numpy as np

from .contract import ActionContract, FusionConfig, TERMINAL_BEARING_RADIUS_M


def _resize_bilinear_nchw(array: np.ndarray, height: int, width: int) -> np.ndarray:
    _, _, source_h, source_w = array.shape
    if (source_h, source_w) == (height, width):
        return array.astype(np.float32, copy=True)
    source_y = (np.arange(height, dtype=np.float32) + 0.5) * (source_h / height) - 0.5
    source_x = (np.arange(width, dtype=np.float32) + 0.5) * (source_w / width) - 0.5
    y0 = np.floor(source_y).astype(np.int64)
    x0 = np.floor(source_x).astype(np.int64)
    y1 = y0 + 1
    x1 = x0 + 1
    wy = (source_y - y0).astype(np.float32)[:, None]
    wx = (source_x - x0).astype(np.float32)[None, :]
    y0 = np.clip(y0, 0, source_h - 1)
    y1 = np.clip(y1, 0, source_h - 1)
    x0 = np.clip(x0, 0, source_w - 1)
    x1 = np.clip(x1, 0, source_w - 1)
    top_left = array[:, :, y0[:, None], x0[None, :]]
    top_right = array[:, :, y0[:, None], x1[None, :]]
    bottom_left = array[:, :, y1[:, None], x0[None, :]]
    bottom_right = array[:, :, y1[:, None], x1[None, :]]
    top = top_left * (1.0 - wx) + top_right * wx
    bottom = bottom_left * (1.0 - wx) + bottom_right * wx
    return (top * (1.0 - wy) + bottom * wy).astype(np.float32)


def _resize_nearest_nchw(array: np.ndarray, height: int, width: int) -> np.ndarray:
    _, _, source_h, source_w = array.shape
    y = np.floor(np.arange(height) * (source_h / height)).astype(np.int64)
    x = np.floor(np.arange(width) * (source_w / width)).astype(np.int64)
    y = np.clip(y, 0, source_h - 1)
    x = np.clip(x, 0, source_w - 1)
    return array[:, :, y[:, None], x[None, :]].astype(np.float32, copy=True)


def _image_nchw(image: np.ndarray, channels: int) -> tuple[np.ndarray, bool]:
    array = np.asarray(image)
    single = array.ndim == 3
    if single:
        array = array[None, ...]
    if array.ndim != 4 or array.shape[-1] not in ({3, 4} if channels == 3 else {1}):
        raise ValueError(f"Expected HWC or NHWC input with {channels} channel(s)")
    array = array[..., :channels]
    return np.ascontiguousarray(array.transpose(0, 3, 1, 2)), single


def prepare_rgb(rgb: np.ndarray, cfg: FusionConfig = FusionConfig()) -> np.ndarray:
    array, single = _image_nchw(rgb, 3)
    array = array.astype(np.float32) / 255.0
    result = _resize_bilinear_nchw(array, cfg.image_height, cfg.image_width)
    return result[0] if single else result


def prepare_depth(
    depth: np.ndarray, cfg: FusionConfig = FusionConfig()
) -> tuple[np.ndarray, np.ndarray]:
    array = np.asarray(depth)
    if array.ndim == 2:
        array = array[..., None]
    array, single = _image_nchw(array, 1)
    array = _resize_nearest_nchw(array.astype(np.float32), cfg.image_height, cfg.image_width)
    valid = np.isfinite(array) & (array >= cfg.depth_min_m) & (array <= cfg.depth_max_m)
    normalized = np.where(
        valid,
        (array - cfg.depth_min_m) / (cfg.depth_max_m - cfg.depth_min_m),
        1.0,
    ).astype(np.float32)
    mask = valid.astype(np.float32)
    if single:
        return normalized[0], mask[0]
    return normalized, mask


def bin_lidar_xy(
    points_xy: np.ndarray, cfg: FusionConfig = FusionConfig()
) -> np.ndarray:
    points = np.asarray(points_xy, dtype=np.float32)
    if points.ndim < 2 or points.shape[-1] != 2:
        raise ValueError("Expected (N,2) or (B,N,2) lidar points")
    batch = points.reshape(-1, points.shape[-2], 2)
    output = np.full((len(batch), cfg.lidar_bins), cfg.depth_max_m, dtype=np.float32)
    for index, xy in enumerate(batch):
        radius = np.hypot(xy[:, 0], xy[:, 1])
        valid = np.isfinite(radius) & np.isfinite(xy).all(axis=1)
        valid &= (radius >= cfg.depth_min_m) & (radius <= cfg.depth_max_m)
        if not np.any(valid):
            continue
        bearing = np.arctan2(
            xy[valid, 1].astype(np.float64), xy[valid, 0].astype(np.float64)
        )
        bins = np.rint((bearing + np.pi) * cfg.lidar_bins / (2 * np.pi)).astype(np.int64)
        bins %= cfg.lidar_bins
        np.minimum.at(output[index], bins, radius[valid])
    if points.ndim == 2:
        return output[0]
    return output.reshape(*points.shape[:-2], cfg.lidar_bins)


def _clean_scan(scan: np.ndarray, bins: int) -> np.ndarray:
    array = np.asarray(scan, dtype=np.float32)
    array = np.where(np.isfinite(array), array, 12.0)
    return np.clip(array, 0.0, 12.0).reshape(-1, bins)


class ObservationHistory:
    def __init__(self, num_envs: int, cfg: FusionConfig = FusionConfig()):
        self.cfg = cfg
        self._history = np.full(
            (num_envs, cfg.lidar_history, cfg.lidar_bins), cfg.depth_max_m, dtype=np.float32
        )
        self._initialized = np.zeros(num_envs, dtype=bool)

    def _ids(self, env_ids) -> np.ndarray:
        if env_ids is None:
            return np.arange(self._history.shape[0], dtype=np.int64)
        return np.asarray(env_ids, dtype=np.int64).reshape(-1)

    def _scan(self, scan, ids: np.ndarray) -> np.ndarray:
        array = _clean_scan(scan, self.cfg.lidar_bins)
        if array.shape[0] == 1 and len(ids) > 1:
            array = np.repeat(array, len(ids), axis=0)
        if array.shape != (len(ids), self.cfg.lidar_bins):
            raise ValueError("Lidar history scan shape does not match reset environment IDs")
        return array

    def reset(self, first_scan: np.ndarray, env_ids=None) -> None:
        ids = self._ids(env_ids)
        array = self._scan(first_scan, ids)
        self._history[ids] = array[:, None, :]
        self._initialized[ids] = True

    def append(self, scan: np.ndarray, env_ids=None) -> None:
        ids = self._ids(env_ids)
        array = self._scan(scan, ids)
        for row, env_id in enumerate(ids):
            if self._initialized[env_id]:
                self._history[env_id, :-1] = self._history[env_id, 1:]
                self._history[env_id, -1] = array[row]
            else:
                self._history[env_id] = array[row]
                self._initialized[env_id] = True

    def normalized(self) -> np.ndarray:
        return (self._history / self.cfg.depth_max_m).astype(np.float32)


def encode_state(
    goal_xy,
    robot_xy,
    robot_yaw_rad,
    goal_yaw_rad,
    measured_wheel_rad_s,
    previous_action_rad_s,
    action: ActionContract = ActionContract(),
    fusion: FusionConfig = FusionConfig(),
    *,
    goal_is_final=None,
    continuous_final_bearing: bool = False,
) -> np.ndarray:
    goal = np.asarray(goal_xy, dtype=np.float32)
    robot = np.asarray(robot_xy, dtype=np.float32)
    yaw = np.asarray(robot_yaw_rad, dtype=np.float32)
    goal_yaw = np.asarray(goal_yaw_rad, dtype=np.float32)
    delta = goal - robot
    distance = np.linalg.norm(delta, axis=-1)
    bearing = np.arctan2(delta[..., 1], delta[..., 0]) - yaw
    yaw_error = goal_yaw - yaw
    wheels = np.clip(
        np.asarray(measured_wheel_rad_s, dtype=np.float32) / action.max_wheel_rad_s, -1.0, 1.0
    )
    previous = np.clip(
        np.asarray(previous_action_rad_s, dtype=np.float32) / action.max_wheel_rad_s, -1.0, 1.0
    )
    distance_feature = np.clip(distance, 0.0, fusion.depth_max_m) / fusion.depth_max_m
    goal_kind = []
    bearing_scale = 1.0
    if goal_is_final is not None:
        distance_feature = distance / (distance + 12.0)
        flag = np.broadcast_to(np.asarray(goal_is_final, dtype=np.float32), distance.shape)
        goal_kind.append(flag[..., None])
        if continuous_final_bearing:
            bearing_scale = np.where(flag, np.minimum(distance / TERMINAL_BEARING_RADIUS_M, 1.0), 1.0)
    return np.concatenate(
        [
            distance_feature[..., None],
            (np.sin(bearing) * bearing_scale)[..., None],
            (np.cos(bearing) * bearing_scale)[..., None],
            np.sin(yaw_error)[..., None],
            np.cos(yaw_error)[..., None],
            wheels,
            previous,
            *goal_kind,
        ],
        axis=-1,
    ).astype(np.float32)
