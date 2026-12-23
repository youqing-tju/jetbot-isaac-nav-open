"""Torch equivalents of the NumPy observation preprocessing."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from .contract import ActionContract, FusionConfig, TERMINAL_BEARING_RADIUS_M


def limit_wheel_action(left, right, action: ActionContract = ActionContract()):
    """Tensor form of the shared reverse-speed limit."""
    left = torch.as_tensor(left)
    right = torch.as_tensor(right, device=left.device, dtype=left.dtype)
    linear = action.wheel_radius_m * (left + right) / 2.0
    scale = torch.where(
        linear < 0,
        torch.clamp(action.max_reverse_mps / linear.abs().clamp(min=1e-12), max=1.0),
        torch.ones_like(linear),
    )
    return left * scale, right * scale


def _image_nchw(image: torch.Tensor, channels: int) -> tuple[torch.Tensor, bool]:
    array = torch.as_tensor(image)
    single = array.ndim == 3
    if single:
        array = array.unsqueeze(0)
    if array.ndim != 4 or array.shape[-1] not in ({3, 4} if channels == 3 else {1}):
        raise ValueError(f"Expected HWC or NHWC input with {channels} channel(s)")
    return array[..., :channels].permute(0, 3, 1, 2).contiguous(), single


def prepare_rgb(rgb: torch.Tensor, cfg: FusionConfig = FusionConfig()) -> torch.Tensor:
    array, single = _image_nchw(rgb, 3)
    array = F.interpolate(
        array.float() / 255.0,
        size=(cfg.image_height, cfg.image_width),
        mode="bilinear",
        align_corners=False,
    )
    return array[0] if single else array


def prepare_depth(
    depth: torch.Tensor, cfg: FusionConfig = FusionConfig()
) -> tuple[torch.Tensor, torch.Tensor]:
    array = torch.as_tensor(depth)
    if array.ndim == 2:
        array = array.unsqueeze(-1)
    array, single = _image_nchw(array, 1)
    array = F.interpolate(
        array.float(),
        size=(cfg.image_height, cfg.image_width),
        mode="nearest",
    )
    valid = torch.isfinite(array) & (array >= cfg.depth_min_m) & (array <= cfg.depth_max_m)
    normalized = torch.where(
        valid,
        (array - cfg.depth_min_m) / (cfg.depth_max_m - cfg.depth_min_m),
        torch.ones_like(array),
    )
    mask = valid.to(array.dtype)
    if single:
        return normalized[0], mask[0]
    return normalized, mask


def bin_lidar_xy(
    points_xy: torch.Tensor, cfg: FusionConfig = FusionConfig()
) -> torch.Tensor:
    points = torch.as_tensor(points_xy)
    if not points.is_floating_point():
        points = points.float()
    if points.ndim < 2 or points.shape[-1] != 2:
        raise ValueError("Expected (N,2) or (B,N,2) lidar points")
    batch = points.reshape(-1, points.shape[-2], 2)
    output = torch.full(
        (len(batch), cfg.lidar_bins), cfg.depth_max_m, dtype=points.dtype, device=points.device
    )
    for index, xy in enumerate(batch):
        radius = torch.linalg.vector_norm(xy, dim=-1)
        valid = torch.isfinite(radius) & torch.isfinite(xy).all(dim=-1)
        valid &= (radius >= cfg.depth_min_m) & (radius <= cfg.depth_max_m)
        if not torch.any(valid):
            continue
        bearing = torch.atan2(xy[valid, 1].double(), xy[valid, 0].double())
        bins = torch.round((bearing + torch.pi) * cfg.lidar_bins / (2 * torch.pi)).long()
        bins %= cfg.lidar_bins
        output[index].scatter_reduce_(
            0, bins, radius[valid], reduce="amin", include_self=True
        )
    if points.ndim == 2:
        return output[0]
    return output.reshape(*points.shape[:-2], cfg.lidar_bins)


class TorchObservationHistory:
    def __init__(
        self, num_envs: int, cfg: FusionConfig = FusionConfig(), device=None
    ):
        self.cfg = cfg
        self._history = torch.full(
            (num_envs, cfg.lidar_history, cfg.lidar_bins),
            cfg.depth_max_m,
            dtype=torch.float32,
            device=device,
        )
        self._initialized = torch.zeros(num_envs, dtype=torch.bool, device=device)

    def _ids(self, env_ids) -> torch.Tensor:
        if env_ids is None:
            return torch.arange(self._history.shape[0], device=self._history.device)
        return torch.as_tensor(env_ids, dtype=torch.long, device=self._history.device).reshape(-1)

    def _scan(self, scan, ids: torch.Tensor) -> torch.Tensor:
        array = torch.as_tensor(scan, dtype=torch.float32, device=self._history.device)
        array = torch.nan_to_num(array, nan=12.0, posinf=12.0, neginf=12.0)
        array = torch.clamp(array, 0.0, 12.0).reshape(-1, self.cfg.lidar_bins)
        if array.shape[0] == 1 and len(ids) > 1:
            array = array.repeat(len(ids), 1)
        if array.shape != (len(ids), self.cfg.lidar_bins):
            raise ValueError("Lidar history scan shape does not match environment IDs")
        return array

    def reset(self, first_scan: torch.Tensor, env_ids=None) -> None:
        ids = self._ids(env_ids)
        array = self._scan(first_scan, ids)
        self._history[ids] = array.unsqueeze(1)
        self._initialized[ids] = True

    def append(self, scan: torch.Tensor, env_ids=None) -> None:
        ids = self._ids(env_ids)
        array = self._scan(scan, ids)
        selected = self._history[ids].clone()
        selected = torch.cat([selected[:, 1:], array.unsqueeze(1)], dim=1)
        uninitialized = ~self._initialized[ids]
        if torch.any(uninitialized):
            selected[uninitialized] = array[uninitialized].unsqueeze(1)
        self._history[ids] = selected
        self._initialized[ids] = True

    def normalized(self, env_ids=None) -> torch.Tensor:
        history = self._history if env_ids is None else self._history[env_ids]
        return history / self.cfg.depth_max_m


class TorchDepthHistory:
    def __init__(self, num_envs: int, cfg: FusionConfig = FusionConfig(), device=None):
        self.cfg = cfg
        self._history = torch.zeros(
            (num_envs, cfg.lidar_history, 2, cfg.image_height, cfg.image_width),
            dtype=torch.float32,
            device=device,
        )
        self._history[:, :, 0] = 1.0
        self._initialized = torch.zeros(num_envs, dtype=torch.bool, device=device)

    def _ids(self, env_ids) -> torch.Tensor:
        if env_ids is None:
            return torch.arange(self._history.shape[0], device=self._history.device)
        return torch.as_tensor(env_ids, dtype=torch.long, device=self._history.device).reshape(-1)

    def _frames(self, depth: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
        depth = torch.as_tensor(depth, device=self._history.device)
        distance, mask = prepare_depth(depth, self.cfg)
        if distance.ndim == 3:
            distance = distance.unsqueeze(0)
            mask = mask.unsqueeze(0)
        frames = torch.cat([distance, mask], dim=1)
        if frames.shape[0] == 1 and len(ids) > 1:
            frames = frames.repeat(len(ids), 1, 1, 1)
        expected = (len(ids), 2, self.cfg.image_height, self.cfg.image_width)
        if tuple(frames.shape) != expected:
            raise ValueError("Depth history frame shape does not match environment IDs")
        return frames

    def reset(self, first_depth: torch.Tensor, env_ids=None) -> None:
        ids = self._ids(env_ids)
        frames = self._frames(first_depth, ids)
        self._history[ids] = frames.unsqueeze(1)
        self._initialized[ids] = True

    def append(self, depth: torch.Tensor, env_ids=None) -> None:
        ids = self._ids(env_ids)
        frames = self._frames(depth, ids)
        selected = self._history[ids].clone()
        selected = torch.cat([selected[:, 1:], frames.unsqueeze(1)], dim=1)
        uninitialized = ~self._initialized[ids]
        if torch.any(uninitialized):
            selected[uninitialized] = frames[uninitialized].unsqueeze(1)
        self._history[ids] = selected
        self._initialized[ids] = True

    def observation(self, env_ids=None) -> torch.Tensor:
        return self._history if env_ids is None else self._history[env_ids]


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
) -> torch.Tensor:
    reference = torch.as_tensor(goal_xy)
    device = reference.device

    def tensor(value):
        return torch.as_tensor(value, dtype=torch.float32, device=device)

    goal = tensor(goal_xy)
    robot = tensor(robot_xy)
    yaw = tensor(robot_yaw_rad)
    goal_yaw = tensor(goal_yaw_rad)
    delta = goal - robot
    distance = torch.linalg.vector_norm(delta, dim=-1)
    bearing = torch.atan2(delta[..., 1], delta[..., 0]) - yaw
    yaw_error = goal_yaw - yaw
    wheels = torch.clamp(tensor(measured_wheel_rad_s) / action.max_wheel_rad_s, -1.0, 1.0)
    previous = torch.clamp(tensor(previous_action_rad_s) / action.max_wheel_rad_s, -1.0, 1.0)
    distance_feature = torch.clamp(distance, 0.0, fusion.depth_max_m) / fusion.depth_max_m
    goal_kind = []
    bearing_scale = 1.0
    if goal_is_final is not None:
        distance_feature = distance / (distance + 12.0)
        flag = tensor(goal_is_final).expand_as(distance)
        goal_kind.append(flag.unsqueeze(-1))
        if continuous_final_bearing:
            bearing_scale = torch.where(flag.bool(), (distance / TERMINAL_BEARING_RADIUS_M).clamp_max(1.0), 1.0)
    return torch.cat(
        [
            distance_feature.unsqueeze(-1),
            (torch.sin(bearing) * bearing_scale).unsqueeze(-1),
            (torch.cos(bearing) * bearing_scale).unsqueeze(-1),
            torch.sin(yaw_error).unsqueeze(-1),
            torch.cos(yaw_error).unsqueeze(-1),
            wheels,
            previous,
            *goal_kind,
        ],
        dim=-1,
    )
