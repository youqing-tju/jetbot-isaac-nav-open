import hashlib
import inspect
import json
import tempfile
import unittest
from pathlib import Path

from office_nav.fusion import release
from office_nav.fusion.release import (
    validate_evaluation_file,
    validate_training_files,
    write_model_manifest,
)


class FusionReleaseTest(unittest.TestCase):
    def test_joint_rejects_noncanonical_paths(self):
        check_eval = getattr(release, "validate_joint_evaluation_file", None)
        check_train = getattr(release, "validate_joint_training_files", None)
        self.assertTrue(callable(check_eval) and callable(check_train))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            config = root / "config"
            config.mkdir()
            validation_paths = {role: config / f"{role}_validation.json" for role in ("dynamic", "v1", "composite")}
            train = config / "joint_stage_a_train.json"
            for file in validation_paths.values():
                file.write_text('{"split":"validation","tasks":[]}', encoding="utf-8")
            train.write_text('{"split":"train","tasks":[]}', encoding="utf-8")
            val = validation_paths["dynamic"]
            self.assertEqual(check_train("a", train, config_dir=config), (train, validation_paths))
            self.assertEqual(check_eval(val, config_dir=config), val)
            elsewhere = root / val.name
            elsewhere.write_bytes(val.read_bytes())
            with self.assertRaises(ValueError):
                check_eval(elsewhere, config_dir=config)
            val.write_text('{"split":"train","tasks":[]}', encoding="utf-8")
            with self.assertRaises(ValueError):
                check_eval(val, config_dir=config)
            with self.assertRaises(ValueError):
                check_train("a", train, config_dir=config)
            val.unlink()
            try:
                val.symlink_to(elsewhere)
            except OSError as exc:
                if getattr(exc, "winerror", None) != 1314:
                    raise
            else:
                with self.assertRaises(ValueError):
                    check_eval(val, config_dir=config)

    def test_manifest_preserves_fine_tuning_lineage(self):
        self.assertIn("fine_tuning", inspect.signature(write_model_manifest).parameters)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            weights = root / "latest.zip"
            weights.write_bytes(b"fine-tuned-weights")
            lineage = {
                "parent_model": "/models/parent.zip",
                "parent_steps": 999_936,
                "parent_weight_sha256": "abc",
                "checkpoint_origin": 999_936,
                "additional_steps_target": 247_296,
            }
            manifest_path = write_model_manifest(
                root,
                weights,
                mode="lidar",
                code_commit="abc123",
                fine_tuning=lineage,
            )
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.assertEqual(manifest["fine_tuning"], lineage)

    def test_test_split_is_rejected(self):
        with self.assertRaises(ValueError):
            validate_training_files("v1_test.json", "v1_validation.json")

    def test_any_test_suffix_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Frozen test split"):
            validate_training_files("dynamic_test.json", "dynamic_validation.json")

    def test_manifest_records_hash_contract_and_smoke_status(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            weights = root / "best.zip"
            weights.write_bytes(b"short-smoke-weights")
            manifest_path = write_model_manifest(
                root, weights, mode="depth", code_commit="abc123", short_training=True
            )
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.assertEqual(manifest["weight_sha256"], hashlib.sha256(weights.read_bytes()).hexdigest())
            self.assertEqual(manifest["code_commit"], "abc123")
            self.assertEqual(manifest["map_mode"], "B")
            self.assertEqual(manifest["success"]["position_m"], 0.03)
            self.assertEqual(manifest["success"]["yaw_deg"], 2.0)
            self.assertEqual(manifest["action"]["max_wheel_rad_s"], 8.0)
            self.assertTrue(manifest["short_training"])
            self.assertFalse(manifest["formal_training_completed"])
            self.assertNotIn("rgb", manifest["inputs"])
            self.assertNotIn("depth", manifest["inputs"])
            self.assertEqual(
                manifest["inputs"]["depth_history"]["shape"], [4, 2, 120, 160]
            )
            self.assertEqual(manifest["inputs"]["depth_history"]["reset"], "fill_with_first_frame")
            self.assertEqual(manifest["encoder"]["temporal"], "shared_cnn_frame_delta_gru")
            self.assertEqual(manifest["encoder"]["depth_features"], 64)
            self.assertEqual(manifest["encoder"]["fused_input_features"], 224)

    def test_legacy_rgbd_mode_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            weights = Path(directory) / "best.zip"
            weights.write_bytes(b"legacy")
            with self.assertRaisesRegex(ValueError, "Unsupported model mode"):
                write_model_manifest(directory, weights, mode="rgbd", code_commit="abc123")

    def test_validation_rejects_train_and_test_files(self):
        with self.assertRaises(ValueError):
            validate_evaluation_file("dynamic_train.json")
        with self.assertRaises(ValueError):
            validate_evaluation_file("dynamic_test.json")
        self.assertEqual(
            validate_evaluation_file("dynamic_validation.json").name,
            "dynamic_validation.json",
        )


if __name__ == "__main__":
    unittest.main()
