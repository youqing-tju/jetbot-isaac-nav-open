"""Record Office physics at the policy clock without advancing the simulator."""

from pathlib import Path

import cv2
import numpy as np
from pxr import Gf, Usd, UsdGeom

from office_nav.simulation.video_recorder import _ensure_lights, _look_at


class OfficeRunRecorder:
    width = 960
    height = 540

    def __init__(self, stage, path, start_xy, hz):
        import omni.replicator.core as rep

        self.stage = stage
        self.path = Path(path)
        self.hz = hz
        self.frames = 0
        self.label = "SIM"
        with Usd.EditContext(stage, stage.GetSessionLayer()):
            _ensure_lights(stage)
            camera = UsdGeom.Camera.Define(stage, "/World/FusionRunVideo")
            camera.CreateFocalLengthAttr(19.0)
            camera.CreateClippingRangeAttr((.05, 150.))
            xform = UsdGeom.Xformable(camera)
            self.translation = xform.AddTranslateOp()
            self.orientation = xform.AddOrientOp()
            self.follow(start_xy)
        self.product = rep.create.render_product(str(camera.GetPath()), (self.width, self.height))
        self.annotator = rep.AnnotatorRegistry.get_annotator("rgb")
        self.annotator.attach(self.product)
        self.writer = cv2.VideoWriter(
            str(self.path), cv2.VideoWriter_fourcc(*"mp4v"), hz, (self.width, self.height),
        )
        if not self.writer.isOpened():
            raise RuntimeError(f"Could not write Office video to {self.path}")

    def follow(self, xy):
        x, y = xy
        eye = (x + .45, y - 1.05, 3.08)
        aim = (x, y + .45, .08)
        with Usd.EditContext(self.stage, self.stage.GetSessionLayer()):
            self.translation.Set(Gf.Vec3d(*eye))
            self.orientation.Set(Gf.Quatf(*_look_at(eye, aim)))


    def frame(self, xy, elapsed, gates, *, done=False):
        raw = self.annotator.get_data()
        if isinstance(raw, dict):
            raw = raw["data"]
        pixels = np.asarray(raw)
        if pixels.ndim == 4 and pixels.shape[0] == 1:
            pixels = pixels[0]
        if pixels.ndim != 3 or pixels.shape[:2] != (self.height, self.width):
            raise RuntimeError(f"Office recorder returned an invalid RGB buffer {pixels.shape}")
        color = cv2.cvtColor(pixels[..., :3], cv2.COLOR_RGB2BGR)
        if float(color.mean()) < 3:
            raise RuntimeError("Office recorder received a dark buffer")
        stages = [
            f"{self.label} {elapsed:06.1f} s",
            "CART " + ("PASSED" if "cart" in gates else "AHEAD"),
            "LOW BOX " + ("PASSED" if "box" in gates else "AHEAD"),
        ]
        cv2.rectangle(color, (14, 14), (550, 60), (22, 27, 36), -1)
        cv2.putText(color, "  |  ".join(stages), (26, 45),
                    cv2.FONT_HERSHEY_SIMPLEX, .62, (241, 246, 249), 1, cv2.LINE_AA)
        if done:
            cv2.putText(color, "STOPPED AT GOAL", (27, self.height - 26),
                        cv2.FONT_HERSHEY_SIMPLEX, .82, (62, 242, 131), 2, cv2.LINE_AA)
        self.writer.write(color)
        self.frames += 1
        self.follow(xy)

    def close(self):
        self.writer.release()
