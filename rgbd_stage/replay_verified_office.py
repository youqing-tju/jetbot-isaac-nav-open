"""Render a verified Office run using its recorded physics poses."""

import argparse
import hashlib
import json
import math
import os
import traceback
from pathlib import Path


def verify(args):
    result = json.loads(args.result.read_text(encoding="utf-8"))
    case, = result["episodes"]
    rows = [json.loads(line) for line in args.trace.read_text(encoding="utf-8").splitlines()]
    if not rows or case["terminal"] != rows[-1] or any(r["collision"] or r["contacts"] for r in rows[:-1]):
        raise ValueError("The replay requires a consistent trace with no unreported earlier contact")
    end = rows[-1]
    if case["outcome"] == "collision" and getattr(args, "allow_collision", False):
        if not end["collision"] or not end["contacts"]:
            raise ValueError("A collision replay needs a reported terminal contact")
    elif (case["outcome"] != "success" or end["collision"] or end["contacts"]
          or set(end["gate_pass_s"]) != {"cart", "box"}):
        raise ValueError("The replay requires a completed course or an explicitly requested contact trace")
    if [row["step"] for row in rows] != list(range(1, len(rows) + 1)):
        raise ValueError("The capture has missing physics steps")
    if hashlib.sha256(args.suite.read_bytes()).hexdigest() != result["suite_sha256"]:
        raise ValueError("The replay manifest differs from the recorded task")
    return result, case, rows


def render(app, args, result, case, rows):
    import omni.replicator.core as rep
    import omni.timeline
    import omni.usd
    from pxr import Gf, Usd, UsdGeom

    from office_nav.fusion.office_scenarios import review_tasks
    from rgbd_stage.office_runtime import set_static_box
    from rgbd_stage.record_office_run import OfficeRunRecorder
    from rgbd_stage.scene_config import load_config

    cfg = load_config()
    if hashlib.sha256(Path(cfg["scene"]).read_bytes()).hexdigest() != result["scene_sha256"]:
        raise ValueError("The recording must use the original Office USD")
    report = json.loads(args.suite.read_text(encoding="utf-8"))
    tasks = review_tasks(report) if report["status"] == "geometric_review_examples" else report["tasks"]
    task, = [task for task in tasks if task["id"] == case["task_id"]]
    context = omni.usd.get_context()
    if not context.open_stage(cfg["scene"]):
        raise RuntimeError("Could not open Office for replay")
    omni.timeline.get_timeline_interface().pause()
    app.update()
    stage = context.get_stage()
    robot_prim = stage.GetPrimAtPath(cfg["robot"]["prim"])
    robot = UsdGeom.Xformable(robot_prim)
    chassis = UsdGeom.Xformable(robot_prim.GetChild("chassis"))
    world_robot = robot.ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    world_chassis = chassis.ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    chassis_to_root = (world_chassis * world_robot.GetInverse()).GetInverse()
    world_parent = UsdGeom.Xformable(robot_prim.GetParent()).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    with Usd.EditContext(stage, stage.GetSessionLayer()):
        pose = robot.MakeMatrixXform()
        cart_prim = stage.GetPrimAtPath(cfg["cart"]["prim"])
        cart_prim.SetActive(True)
        cart = UsdGeom.Xformable(cart_prim)
        cart_ops = cart.GetOrderedXformOps()
        cart_shift = next(op for op in cart_ops if op.GetOpType() == UsdGeom.XformOp.TypeTranslate)
        cart.AddRotateZOp(opSuffix="replay_cart").Set(task["cart"]["yaw_deg"])
        for path in ("/World/StaticObstacles/box_gap2", "/World/StaticObstacles/bin_gap3", "/World/Markers"):
            prim = stage.GetPrimAtPath(path)
            if prim.IsValid():
                prim.SetActive(False)
        set_static_box(stage, task["obstacle"])
    if args.dual_view:
        from rgbd_stage.camera_mount import mount_fusion_camera
        from rgbd_stage.record_office_views import OfficeDualViewRecorder
        from rgbd_stage.route_markers import set_route_markers

        set_route_markers(stage, task["start_xy"], task["goal_xy"])
        with Usd.EditContext(stage, stage.GetSessionLayer()):
            camera_path = mount_fusion_camera(stage, cfg["camera"]["prim"], str(chassis.GetPath()))
        recorder = OfficeDualViewRecorder(
            stage, args.out, camera_path, task, [case["start_xy"], *[row["xy"] for row in rows]],
            rows[-1] if case["outcome"] == "collision" else None,
        )
    else:
        recorder = OfficeRunRecorder(stage, args.out / "office-trace-replay.mp4", case["start_xy"], 10.)
        recorder.label = "VERIFIED TRACE"

    def capture(xy, z, yaw, cart_xy, elapsed, gates, stopped):
        transform = Gf.Matrix4d(1.)
        transform.SetRotate(Gf.Rotation(Gf.Vec3d(0., 0., 1.), math.degrees(yaw)))
        transform.SetTranslateOnly(Gf.Vec3d(*xy, z))
        with Usd.EditContext(stage, stage.GetSessionLayer()):
            pose.Set(chassis_to_root * transform * world_parent.GetInverse())
            cart_shift.Set(Gf.Vec3d(*cart_xy, 0.))
        recorder.follow(xy)
        rep.orchestrator.step(rt_subframes=1 if args.dual_view else 2, pause_timeline=True, delta_time=0.0)
        recorder.frame(xy, elapsed, gates, done=stopped)

    try:
        for _ in range(8):
            app.update()
        capture(case["start_xy"], rows[0]["z"], math.radians(task["start_yaw_deg"]),
                task["cart"]["park_xy"], 0., {}, False)
        for r in rows:
            capture(r["xy"], r["z"], r["yaw_rad"], r["cart"]["xy"],
                    r["simulation_s"], r["gate_pass_s"], r["success"])
    finally:
        recorder.close()
    recording = {"frames": recorder.frames, "fps": 10., "mode": "verified_physics_trace_replay"}
    if args.dual_view:
        recording.update(overview="overview.mp4", onboard="onboard.mp4", projections="projections.jsonl")
    else:
        recording["file"] = recorder.path.name
    record = {**result, "recording": recording}
    (args.out / "result.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result", type=Path, required=True)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--suite", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--dual-view", action="store_true", help="Capture Office overview and chassis RGB")
    parser.add_argument("--allow-collision", action="store_true", help="Replay and highlight a verified final contact")
    args = parser.parse_args()
    result, case, rows = verify(args)
    args.out.mkdir(parents=True, exist_ok=False)
    from isaacsim import SimulationApp

    experience = Path(os.environ["JETBOT_ISAAC"]) / "apps/isaacsim.exp.full.kit"
    app = SimulationApp({"headless": True, "fast_shutdown": True, "multi_gpu": False, "width": 640, "height": 480,
                         "extra_args": ["--enable", "isaacsim.ros2.bridge"]}, experience=str(experience))
    try:
        render(app, args, result, case, rows)
    except Exception:
        details = traceback.format_exc()
        (args.out / "error.txt").write_text(details, encoding="utf-8")
        print(details, flush=True)
        raise
    finally:
        app.close()


if __name__ == "__main__":
    main()
