import unittest

import torch

from office_nav.fusion.geometry import (
    box_circle_clearance,
    box_circle_collision,
    ray_aabb_distances,
)
from office_nav.fusion.tasks import load_tasks, localize_task


class FusionGeometryTest(unittest.TestCase):
    def test_low_obstacle_is_invisible_to_lidar_but_collides(self):
        origin = torch.tensor([[[0.0, 0.0, 0.20]]])
        direction = torch.tensor([[[1.0, 0.0, 0.0]]])
        center = torch.tensor([[1.0, 0.0, 0.06]])
        size = torch.tensor([[0.28, 0.28, 0.12]])
        distance = ray_aabb_distances(origin, direction, center, size)
        self.assertTrue(torch.isinf(distance[0, 0]))
        collision = box_circle_collision(
            torch.tensor([[0.9, 0.0]]), center[:, :2], size[:, :2], radius=0.12
        )
        self.assertTrue(collision[0])

    def test_cart_is_visible_to_lidar(self):
        origin = torch.tensor([[[0.0, 0.0, 0.20]]])
        direction = torch.tensor([[[1.0, 0.0, 0.0]]])
        center = torch.tensor([[1.0, 0.0, 0.48]])
        size = torch.tensor([[0.62, 0.42, 0.96]])
        distance = ray_aabb_distances(origin, direction, center, size)
        self.assertAlmostEqual(float(distance[0, 0]), 0.69, places=5)

    def test_local_task_preserves_relative_geometry(self):
        from pathlib import Path

        root = Path(__file__).resolve().parents[1]
        task = load_tasks(root / "office_nav/configs/fusion/v1_train.json")[4]
        local = localize_task(task)
        self.assertEqual(local["start_xy"], (0.0, 0.0))
        self.assertAlmostEqual(local["goal_xy"][1] - local["start_xy"][1], 1.45)
        self.assertAlmostEqual(local["obstacle"]["center"][1], 0.81)
        self.assertAlmostEqual(local["obstacle"]["center"][0], task.obstacle["center"][0] - 1.11)

    def test_box_clearance_uses_robot_radius_and_inactive_geometry(self):
        center = torch.tensor([[1.0, 0.0], [5.0, 0.0]])
        size = torch.tensor([[0.4, 0.4], [1.0, 1.0]])
        clearance = box_circle_clearance(
            torch.tensor([[0.0, 0.0], [0.0, 0.0]]),
            center,
            size,
            radius=0.12,
            active=torch.tensor([True, False]),
        )
        self.assertAlmostEqual(float(clearance[0]), 0.68, places=5)
        self.assertTrue(torch.isinf(clearance[1]))


if __name__ == "__main__":
    unittest.main()
