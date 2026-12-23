import csv
import json
import tempfile
import unittest
from pathlib import Path

from office_nav.fusion.ppo_history import (
    candidate_validation_rows,
    export_stage_data,
    parse_sb3_json_progress,
    parse_sb3_iterations,
)


SB3_SAMPLE = """
------------------------------
| time/              |       |
|    fps             | 500   |
|    iterations      | 1     |
|    time_elapsed    | 10    |
|    total_timesteps | 10752 |
------------------------------
---------------------------------
| rollout/           |          |
|    ep_len_mean     | 120      |
|    ep_rew_mean     | -4.5     |
| time/              |          |
|    fps             | 490      |
|    iterations      | 2        |
|    time_elapsed    | 20       |
|    total_timesteps | 21504    |
| train/             |          |
|    approx_kl       | 0.01     |
|    clip_fraction   | 0.125    |
|    value_loss      | 0.25     |
---------------------------------
"""


class PpoHistoryTest(unittest.TestCase):
    def test_json_progress_assigns_delayed_train_metrics_to_their_update(self):
        records = [
            {
                "time/iterations": 1,
                "time/total_timesteps": 1_010_688,
                "time/fps": 500,
                "rollout/ep_rew_mean": 2.0,
            },
            {
                "time/iterations": 2,
                "time/total_timesteps": 1_021_440,
                "time/fps": 490,
                "rollout/ep_rew_mean": 3.0,
                "train/n_updates": 188,
                "train/approx_kl": 0.01,
            },
            {
                "time/iterations": 2,
                "time/total_timesteps": 1_021_440,
                "train/n_updates": 190,
                "train/approx_kl": 0.02,
            },
        ]
        text = "\n".join(json.dumps(record) for record in records)
        rows = parse_sb3_json_progress(text, 999_936, 10_752, 2)
        self.assertEqual([row["iteration"] for row in rows], [1, 2])
        self.assertEqual(rows[0]["approx_kl"], 0.01)
        self.assertEqual(rows[1]["approx_kl"], 0.02)
        self.assertEqual(rows[0]["total_timesteps"], 1_010_688)
        self.assertEqual(rows[1]["ep_rew_mean"], 3.0)

    def test_parse_sb3_iterations_merges_rollout_and_train_sections(self):
        rows = parse_sb3_iterations(SB3_SAMPLE)
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["iteration"], 1)
        self.assertEqual(rows[0]["total_timesteps"], 10752)
        self.assertEqual(rows[0]["ep_rew_mean"], -4.5)
        self.assertEqual(rows[1]["fps"], 490)
        self.assertEqual(rows[1]["approx_kl"], 0.01)
        self.assertEqual(rows[1]["clip_fraction"], 0.125)
        self.assertEqual(rows[1]["value_loss"], 0.25)

    def test_candidate_rows_keep_dynamic_and_v1_separate(self):
        selection = {
            "mode": "depth",
            "test_split_accessed": False,
            "candidates": [
                {
                    "step": 250112,
                    "dynamic_summary": {
                        "success_rate": 1.0,
                        "collision_rate": 0.0,
                        "timeout_rate": 0.0,
                    },
                    "v1_summary": {
                        "success_rate": 0.0,
                        "collision_rate": 1.0,
                        "timeout_rate": 0.0,
                    },
                }
            ],
        }
        rows = candidate_validation_rows(selection)
        self.assertEqual([row["split"] for row in rows], ["dynamic", "v1"])
        self.assertEqual(rows[0]["model"], "L+D")
        self.assertEqual(rows[0]["success_rate"], 1.0)
        self.assertEqual(rows[1]["collision_rate"], 1.0)

    def test_candidate_rows_reject_any_test_split_access(self):
        with self.assertRaisesRegex(ValueError, "test split"):
            candidate_validation_rows({"test_split_accessed": True, "candidates": []})

    def test_export_stage_data_writes_only_derived_validation_csv(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "archive"
            fusion = root / "runs" / "fusion"
            for mode in ("lidar", "depth"):
                run = fusion / f"pretrain_{mode}_s1"
                run.mkdir(parents=True)
                (run / "train.log").write_text(SB3_SAMPLE, encoding="utf-8")
                summary = {
                    "success_rate": 1.0,
                    "collision_rate": 0.0,
                    "timeout_rate": 0.0,
                    "mean_position_error_m": 0.02,
                    "mean_abs_heading_error_deg": 1.0,
                    "mean_success_completion_time_s": 3.0,
                    "min_clearance_m": 0.1,
                }
                selection = {
                    "mode": mode,
                    "selected_step": 21504,
                    "test_split_accessed": False,
                    "candidates": [
                        {"step": 21504, "dynamic_summary": summary, "v1_summary": summary}
                    ],
                }
                (run / "candidate_selection.json").write_text(
                    json.dumps(selection), encoding="utf-8"
                )
                report = {
                    "mode": mode,
                    "model_steps": 21504,
                    "task_file": "office_nav/configs/fusion/dynamic_validation.json",
                    "test_split_accessed": False,
                    "episodes": [
                        {
                            "task_id": "T0-V01",
                            "family": "T0",
                            "seed": 1,
                            "phase": 0.0,
                            "success": True,
                            "collision": False,
                            "timeout": False,
                            "steps": 30,
                            "episode_time_s": 3.0,
                            "completion_time_s": 3.0,
                            "position_error_m": 0.02,
                            "heading_error_deg": 1.0,
                            "min_clearance_m": 0.1,
                        }
                    ],
                }
                for split in ("dynamic", "v1"):
                    split_report = dict(
                        report,
                        task_file=f"office_nav/configs/fusion/{split}_validation.json",
                    )
                    (run / f"eval_{split}_21504.json").write_text(
                        json.dumps(split_report), encoding="utf-8"
                    )
            benchmark = fusion / "benchmark_depth2_21504"
            benchmark.mkdir(parents=True)
            (benchmark / "throughput.json").write_text(
                json.dumps(
                    {
                        "mode": "depth",
                        "steps": 21504,
                        "num_envs": 2,
                        "elapsed_s": 40.0,
                        "env_steps_per_wall_s": 537.6,
                    }
                ),
                encoding="utf-8",
            )

            result = export_stage_data(root, Path(directory) / "result")
            self.assertEqual(result["counts"]["training_iterations"], 4)
            self.assertEqual(result["counts"]["evaluation_episodes"], 4)
            data_dir = Path(directory) / "result" / "data"
            self.assertEqual(len(list(data_dir.glob("*.csv"))), 5)
            with (data_dir / "ppo_training_metrics.csv").open(
                newline="", encoding="utf-8"
            ) as handle:
                rows = list(csv.DictReader(handle))
            self.assertNotIn(b"\r\n", (data_dir / "ppo_training_metrics.csv").read_bytes())
            self.assertEqual(rows[-1]["model"], "L+D")
            self.assertEqual(rows[-1]["total_timesteps"], "21504")
            self.assertEqual(len(result["sources"]), 9)
            self.assertFalse(any("_test" in item["path"] for item in result["sources"]))


if __name__ == "__main__":
    unittest.main()
