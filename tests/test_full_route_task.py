import json
import math
from pathlib import Path
import unittest

from office_nav.envs.route_guided import task_route
from office_nav.evaluation.tasks import load_tasks


ROOT=Path(__file__).resolve().parents[1]


class FullRouteTaskTest(unittest.TestCase):
    def test_route_kind_is_independent_of_cart_mode(self):
        start=(3.2,-14.3);goal=(1.6,-3.46)
        full=task_route(start,goal,'timeline','full')
        local=task_route(start,goal,'timeline','local')
        self.assertGreater(len(full),2)
        self.assertEqual(len(local),2)
        self.assertEqual(full[0].tolist(),list(start))
        self.assertEqual(full[-1].tolist(),list(goal))

    def test_legacy_mode_fallback_is_unchanged(self):
        start=(3.2,-14.3);goal=(1.6,-3.46)
        self.assertGreater(len(task_route(start,goal,'park_east')),2)
        self.assertEqual(len(task_route(start,goal,'timeline')),2)

    def test_frozen_dynamic_task_config(self):
        tasks=load_tasks(ROOT/'office_nav/configs/full_route_tasks.json')
        self.assertEqual(len(tasks),1)
        task=tasks[0]
        self.assertEqual(task['id'],'FULL-DYN-01')
        self.assertEqual(task['route_kind'],'full')
        self.assertEqual(task['cart_mode'],'timeline')
        self.assertAlmostEqual(task['phase'],17/33,places=9)
        self.assertLess(math.dist((task['start_x'],task['start_y']),(3.2,-14.3)),1e-9)
        self.assertLess(math.dist((task['goal_x'],task['goal_y']),(1.6,-3.46)),1e-9)


if __name__=='__main__':unittest.main()
