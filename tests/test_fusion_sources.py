import csv
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "archive/handoffs/office_student2_20261124"


class FusionSourceTest(unittest.TestCase):
    def test_task_ids_are_unique_and_disjoint(self):
        groups = {}
        for kind in ("train", "validation", "test"):
            with (SOURCE / f"{kind}.csv").open(encoding="utf-8") as fh:
                rows = list(csv.DictReader(fh))
            groups[kind] = {row["id"] for row in rows}
            self.assertEqual(len(rows), len(groups[kind]))
        self.assertEqual(
            [len(groups[k]) for k in ("train", "validation", "test")],
            [9, 3, 3],
        )
        self.assertFalse(groups["train"] & groups["validation"])
        self.assertFalse(groups["train"] & groups["test"])
        self.assertFalse(groups["validation"] & groups["test"])


if __name__ == "__main__":
    unittest.main()
