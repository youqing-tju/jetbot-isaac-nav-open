import json
import shutil
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

import numpy as np
from PIL import Image

from office_nav.checks.check_rgbd_scene import check_samples
from office_nav.fusion.preprocess import prepare_rgb


ROOT = Path(__file__).resolve().parents[1]
SAMPLES = ROOT / "rgbd_stage/samples"


class RgbdSampleTest(unittest.TestCase):
    def test_depth_is_aligned_float_meters(self):
        root = ROOT / "rgbd_stage/samples/reset_01"
        depth = np.load(root / "depth.npy")
        self.assertEqual(depth.shape, (480, 640, 1))
        self.assertEqual(depth.dtype, np.float32)
        finite = depth[np.isfinite(depth)]
        self.assertTrue(((finite == 0) | (finite > 0)).all())
        self.assertTrue((finite[finite > 0] > 0.05).any())

    def test_sample_records_shared_frame_and_reset_state(self):
        root = ROOT / "rgbd_stage/samples/reset_01"
        state = json.loads((root / "state.json").read_text(encoding="utf-8"))
        self.assertGreaterEqual(state["frame_index"], 1)
        self.assertEqual(state["depth"]["frame_index"], state["frame_index"])
        self.assertEqual(state["rgb"]["frame_index"], state["frame_index"])
        self.assertEqual(state["depth"]["units"], "m")
        self.assertEqual(state["depth"]["annotator"], "distance_to_image_plane")
        self.assertTrue(state["checks"]["wheel_targets_zero"])
        self.assertTrue(state["checks"]["root_velocity_zero"])


class RgbBackendInputTest(unittest.TestCase):
    def test_backend_receives_prepared_rgb_and_sample_timing(self):
        backend = Mock()
        report = check_samples(SAMPLES, 3, rgb_backend=backend)

        self.assertEqual(backend.call_count, 3)
        for call, result in zip(backend.call_args_list, report["resets"]):
            rgb, frame, sim_time = call.args
            sample = SAMPLES / result["sample"]
            state = json.loads((sample / "state.json").read_text(encoding="utf-8"))
            with Image.open(sample / "rgb.png") as image:
                np.testing.assert_array_equal(rgb, prepare_rgb(np.asarray(image)))
            self.assertEqual(rgb.shape, (3, 120, 160))
            self.assertEqual(rgb.dtype, np.float32)
            self.assertEqual(frame, state["frame_index"])
            self.assertEqual(sim_time, state["observation_sim_time"])
            self.assertTrue(result["checks"]["rgb8_input"])
            self.assertTrue(result["checks"]["rgb_preprocess"])

    def test_backend_skips_missing_or_invalid_frame(self):
        with TemporaryDirectory() as temporary:
            samples = Path(temporary)
            sample = samples / "reset_01"
            shutil.copytree(SAMPLES / sample.name, sample)
            backend = Mock()

            state_path = sample / "state.json"
            original_state = state_path.read_text(encoding="utf-8")
            mismatched = json.loads(original_state)
            mismatched["rgb"]["frame_index"] += 1
            state_path.write_text(json.dumps(mismatched), encoding="utf-8")
            with self.assertRaisesRegex(AssertionError, "reset_01.*shared_rgb_frame"):
                check_samples(samples, 1, rgb_backend=backend)
            state_path.write_text(original_state, encoding="utf-8")
            with Image.open(sample / "rgb.png") as image:
                grayscale = image.convert("L")
            grayscale.save(sample / "rgb.png")
            with self.assertRaisesRegex(AssertionError, "reset_01.*rgb8_input"):
                check_samples(samples, 1, rgb_backend=backend)
            (sample / "rgb.png").unlink()
            with self.assertRaises(FileNotFoundError):
                check_samples(samples, 1, rgb_backend=backend)
            backend.assert_not_called()


if __name__ == "__main__":
    unittest.main()
