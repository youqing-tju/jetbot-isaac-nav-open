"""Small vectorized geometry checks shared by the Lab environment and tests."""

import torch


def ray_aabb_distances(
    ray_starts: torch.Tensor,
    ray_directions: torch.Tensor,
    box_centers: torch.Tensor,
    box_sizes: torch.Tensor,
    active: torch.Tensor | None = None,
) -> torch.Tensor:
    """Intersect N environments' B rays with one axis-aligned box per environment."""
    centers = torch.as_tensor(box_centers, device=ray_starts.device, dtype=ray_starts.dtype)
    sizes = torch.as_tensor(box_sizes, device=ray_starts.device, dtype=ray_starts.dtype)
    minimum = (centers - sizes / 2).unsqueeze(1)
    maximum = (centers + sizes / 2).unsqueeze(1)
    safe_directions = torch.where(
        ray_directions == 0,
        torch.full_like(ray_directions, 1e-12),
        ray_directions,
    )
    first = (minimum - ray_starts) / safe_directions
    second = (maximum - ray_starts) / safe_directions
    near = torch.minimum(first, second).amax(dim=-1)
    far = torch.maximum(first, second).amin(dim=-1)
    valid = (far >= torch.clamp(near, min=0.0)) & (far >= 0.0)
    if active is not None:
        valid &= torch.as_tensor(active, device=ray_starts.device).bool().unsqueeze(1)
    distance = torch.where(near >= 0.0, near, torch.zeros_like(near))
    return torch.where(valid, distance, torch.full_like(distance, float("inf")))


def box_circle_collision(
    robot_xy: torch.Tensor,
    box_centers_xy: torch.Tensor,
    box_sizes_xy: torch.Tensor,
    radius: float,
    active: torch.Tensor | None = None,
) -> torch.Tensor:
    """Return whether a robot safety circle overlaps each axis-aligned box in XY."""
    robot = torch.as_tensor(robot_xy)
    centers = torch.as_tensor(box_centers_xy, device=robot.device, dtype=robot.dtype)
    sizes = torch.as_tensor(box_sizes_xy, device=robot.device, dtype=robot.dtype)
    clearance = box_circle_clearance(robot_xy, box_centers_xy, box_sizes_xy, radius, active)
    return clearance <= 0.0


def box_circle_clearance(
    robot_xy: torch.Tensor,
    box_centers_xy: torch.Tensor,
    box_sizes_xy: torch.Tensor,
    radius: float,
    active: torch.Tensor | None = None,
) -> torch.Tensor:
    """Return XY clearance from the robot safety circle to each box."""
    robot = torch.as_tensor(robot_xy)
    centers = torch.as_tensor(box_centers_xy, device=robot.device, dtype=robot.dtype)
    sizes = torch.as_tensor(box_sizes_xy, device=robot.device, dtype=robot.dtype)
    delta = torch.abs(robot - centers)
    outside = torch.clamp(delta - sizes / 2, min=0.0)
    clearance = torch.linalg.vector_norm(outside, dim=-1) - radius
    if active is not None:
        clearance = torch.where(
            torch.as_tensor(active, device=robot.device).bool(),
            clearance,
            torch.full_like(clearance, float("inf")),
        )
    return clearance
