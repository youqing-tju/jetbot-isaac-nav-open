"""Capture synchronized overview and vehicle RGB from an Office pose replay."""

import itertools
import json

import cv2
import numpy as np
from pxr import Gf, Usd, UsdGeom

from office_nav.simulation.video_recorder import _ensure_lights, _look_at


FOCAL_LENGTH = 14.0
HORIZONTAL_APERTURE = 22.
VERTICAL_APERTURE = 16.5


class RgbStream:
    def __init__(self, camera_path, path, size):
        import omni.replicator.core as rep

        self.width, self.height = size
        self.product = rep.create.render_product(camera_path, size)
        self.annotator = rep.AnnotatorRegistry.get_annotator("rgb")
        self.annotator.attach([self.product])
        self.writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10., size)
        if not self.writer.isOpened():
            raise RuntimeError(f"Could not write Office replay view {path}")

    def write(self):
        raw = self.annotator.get_data()
        if isinstance(raw, dict):
            raw = raw["data"]
        frame = np.asarray(raw)
        if frame.ndim == 4 and frame.shape[0] == 1:
            frame = frame[0]
        if frame.ndim != 3 or frame.shape[:2] != (self.height, self.width) or frame.shape[2] < 3:
            raise RuntimeError(f"Office replay received a malformed camera frame {frame.shape}")
        color = cv2.cvtColor(frame[..., :3], cv2.COLOR_RGB2BGR)
        self.writer.write(color)
        return color

    def close(self):
        self.writer.release()


class OfficeDualViewRecorder:
    """Capture two cameras before applying the next recorded chassis pose."""

    def __init__(self, stage, out, onboard_path, task, poses, collision):
        self.stage = stage
        self.out = out
        self.poses = np.asarray(poses)
        self.endpoints = {key: (*task[key], .026) for key in ("start_xy", "goal_xy")}
        self.collision = collision
        self.corners = []
        if collision is not None:
            prim = stage.GetPrimAtPath(collision["contacts"][0])
            if not prim.IsValid():
                raise ValueError("The reported contact prim is absent from the source scene")
            cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_],
                                      useExtentsHint=False, ignoreVisibility=True)
            bounds = cache.ComputeWorldBound(prim).ComputeAlignedRange()
            self.corners = list(itertools.product(*zip(bounds.GetMin(), bounds.GetMax())))

        self.frames = 0
        with Usd.EditContext(stage, stage.GetSessionLayer()):
            _ensure_lights(stage)
            camera = UsdGeom.Camera.Define(stage, "/World/OfficeReplayOverview")
            camera.CreateFocalLengthAttr(FOCAL_LENGTH)
            camera.CreateHorizontalApertureAttr(HORIZONTAL_APERTURE)
            camera.CreateVerticalApertureAttr(VERTICAL_APERTURE)
            camera.CreateClippingRangeAttr((.05, 120.))
            xform = UsdGeom.Xformable(camera)
            self.translation = xform.AddTranslateOp()
            self.rotation = xform.AddOrientOp()
        self.follow(self.poses[0])
        self.overview = RgbStream(str(camera.GetPath()), out / "overview.mp4", (960, 720))
        try:
            self.onboard = RgbStream(onboard_path, out / "onboard.mp4", (480, 360))
        except Exception:
            self.overview.close()
            raise
        self.projections = (out / "projections.jsonl").open("x", encoding="utf-8")

    def follow(self, _xy):
        # Smooth only the camera position. All physical poses are replayed unchanged.
        i = self.frames
        x, y = self.poses[max(0, i - 4):i + 5].mean(axis=0)
        # Keep the lens above the route and below the ceiling and corridor beams.
        self.eye = np.array((x + .10, y - .24, 1.90))
        self.aim = np.array((x + .04, y + .25, .045))
        with Usd.EditContext(self.stage, self.stage.GetSessionLayer()):
            self.translation.Set(Gf.Vec3d(*self.eye))
            self.rotation.Set(Gf.Quatf(*_look_at(self.eye, self.aim)))

    def project(self, xyz):
        forward = self.aim - self.eye
        forward /= np.linalg.norm(forward)
        right = np.cross(forward, [0., 0., 1.])
        right /= np.linalg.norm(right)
        up = np.cross(right, forward)
        delta = np.asarray(xyz) - self.eye
        depth = float(forward @ delta)
        if depth <= .05:
            return None
        return [
            .5 + FOCAL_LENGTH * float(right @ delta) / (HORIZONTAL_APERTURE * depth),
            .5 - FOCAL_LENGTH * float(up @ delta) / (VERTICAL_APERTURE * depth),
        ]

    def frame(self, _xy, elapsed, _gates, *, done=False):
        overview = self.overview.write()
        onboard = self.onboard.write()
        if self.frames == 0:
            cv2.imwrite(str(self.out / "overview-preview.png"), overview)
            cv2.imwrite(str(self.out / "onboard-preview.png"), onboard)
        if self.frames % 120 == 0:
            print(f"Office replay sample {self.frames}, simulation {elapsed:.1f} s", flush=True)
        annotation = {key: self.project(point) for key, point in self.endpoints.items()}
        if self.collision is not None and elapsed >= self.collision["simulation_s"] - 1e-6:
            annotation["contact_box"] = [self.project(point) for point in self.corners]
            annotation["contact_center"] = self.project((*self.collision["xy"], .024))
        annotation.update(frame=self.frames, simulation_s=elapsed)
        self.projections.write(json.dumps(annotation, allow_nan=False) + "\n")
        self.frames += 1

    def close(self):
        self.overview.close()
        self.onboard.close()
        self.projections.close()
