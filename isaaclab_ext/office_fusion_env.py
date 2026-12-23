"""CLI wrapper for the temporal-depth Lab environment and contract smoke."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path


REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))


def _joint_reset_and_timeout_checks(env):
    import numpy as np
    import torch
    from pxr import UsdGeom
    import omni.usd

    from isaaclab_ext.office_fusion_env_impl import BASE_OBSTACLE_SIZE
    from isaaclab_ext.fusion_sb3 import JointFusionVecEnvWrapper

    slot = torch.tensor([0], device=env.device)
    tasks = {task.id: index for index, task in enumerate(env._tasks)}
    old_lidar = env.lidar_history.normalized()[1].clone()
    old_depth = env.depth_history.observation()[1].clone()
    stage = omni.usd.get_context().get_stage()
    mesh = UsdGeom.Xformable(stage.GetPrimAtPath("/World/envs/env_0/TaskObstacle/geometry/mesh"))
    sizes = []
    for task_id in ("C1-T01", "T0-01", "V1-T01"):
        env.cfg.fixed_task_index = tasks[task_id]
        env._reset_idx(slot)
        scale = next(
            (list(op.Get()) for op in mesh.GetOrderedXformOps() if op.GetOpType() == UsdGeom.XformOp.TypeScale),
            [1.0] * 3,
        )
        sizes.append((np.array(scale) * BASE_OBSTACLE_SIZE, env._obstacle_size[0].cpu().numpy().copy()))
    checks = {
        "joint_visual_resize_after_hidden": (
            np.allclose(*sizes[0], atol=1e-6) and np.allclose(*sizes[2], atol=1e-6)
        ),
        "joint_other_slot_history_unchanged": (
            torch.equal(old_lidar, env.lidar_history.normalized()[1])
            and torch.equal(old_depth, env.depth_history.observation()[1])
        ),
    }
    wrapper = JointFusionVecEnvWrapper(env)
    obs = wrapper.reset()
    expected_reset_distance = float(obs["state"][0, 0])
    env._goal_pos[0] = env._local_xy()[0] + torch.tensor((0.0, 3.16), device=env.device)
    env._task_max_steps[0] = 3
    actions = np.zeros((env.num_envs, 2), dtype=np.float32)
    for step in range(1, 4):
        previous = {key: value[0].copy() for key, value in obs.items()}
        obs, _, done, infos = wrapper.step(actions)
        if done[0]:
            break
    info = infos[0]
    terminal = info.get("terminal_observation")
    checks["joint_timeout_counts_actual_steps"] = (
        step == 3 and bool(info["TimeLimit.truncated"]) and int(info["episode"]["l"]) == int(info["steps"]) == 3
    )
    checks["joint_timeout_terminal_observation"] = bool(
        terminal is not None
        and set(terminal) == set(previous)
        and all(np.isfinite(value).all() for value in terminal.values())
        and np.isclose(terminal["state"][0] * 12.0, float(info["position_error_m"]), atol=1e-5)
        and all(np.array_equal(terminal[key][:-1], previous[key][1:]) for key in ("depth_history", "lidar_history"))
    )
    checks["joint_timeout_reset_first_frame"] = bool(
        np.isclose(obs["state"][0, 0], expected_reset_distance, atol=1e-5)
        and all(np.array_equal(obs[key][0], np.repeat(obs[key][0, :1], 4, axis=0))
                for key in ("depth_history", "lidar_history"))
    )
    for natural_end in ("collision", "success"):
        wrapper.reset()
        if natural_end == "collision":
            pose = torch.cat((env.robot.data.root_pos_w[slot], env.robot.data.root_quat_w[slot]), dim=1)
            pose[0, :2] = env.scene.env_origins[0, :2] + env._obstacle_center[0, :2]
            env.robot.write_root_pose_to_sim(pose, env_ids=slot)
        else:
            for _ in range(12):
                wrapper.step(actions)
            env._goal_pos[0] = env._local_xy()[0]
            env._goal_yaw[0] = env.robot.data.heading_w[0]
            env._hold_steps[0] = 4
        env._task_max_steps[0] = env.episode_length_buf[0] + 1
        _, _, done, infos = wrapper.step(actions)
        checks[f"joint_{natural_end}_before_timeout"] = bool(
            done[0] and infos[0][natural_end] and not infos[0]["timeout"] and not infos[0]["TimeLimit.truncated"]
        )
    return checks


def _joint_reward_checks(env):
    import numpy as np
    import torch

    slot = torch.tensor([0], device=env.device)
    tasks = {task.id: index for index, task in enumerate(env._tasks)}

    def prepare(task_id, seed=1):
        env.cfg.fixed_task_index = tasks[task_id]
        env._phase_rng = np.random.default_rng(seed)
        env.reset()

    def sample(xy):
        pose = torch.cat((env.robot.data.root_pos_w[slot], env.robot.data.root_quat_w[slot]), dim=1)
        pose[0, :2] = env.scene.env_origins[0, :2] + torch.as_tensor(xy, device=env.device)
        env.robot.write_root_pose_to_sim(pose, env_ids=slot)
        env.sim.forward()
        env.episode_length_buf[0] += 1
        env._get_dones()
        env._get_rewards()
        return {key: value[0].clone() for key, value in env.extras.items() if isinstance(value, torch.Tensor)}

    ordered = []
    for task_id, seed, first in (("C1-T04", 1, "cart"), ("C1-T01", 25, "obstacle")):
        prepare(task_id, seed)
        # Keep the cart away laterally. Its fixed pass line still applies.
        env._cart_active[0] = False
        before, after = sorted(env._pass_thresholds[0].tolist())
        early = sample((2.0, (before + after) / 2))
        late = sample((2.0, after + 0.02))
        back = sample((2.0, before - 0.02))
        again = sample((2.0, after + 0.02))
        ordered.append(
            bool(early[f"{first}_passed"] and early["step_pass"] == 5 and late["step_pass"] == 5
                 and late["cart_passed"] and late["obstacle_passed"] and back["step_pass"] == 0
                 and again["step_pass"] == 0)
        )
    prepare("C1-T04")
    env._obstacle_active[0] = False
    env._cart_active[0] = True
    lane_y = env._cart_lane_y[0].item()
    env._cart_center[0, 0] = 0.62
    initial = sample((0.0, lane_y))
    env._cart_center[0, 0] = 0.48
    approaching = sample((0.0, lane_y))
    env._cart_center[0, 0] = 0.62
    receding = sample((0.0, lane_y))
    prepare("V1-T01")
    box = sample(env._obstacle_center[0, :2])
    wall = sample((0.0, -1.90))
    prepare("C1-T04")
    env._cart_active[0] = True
    cart = sample(env._cart_center[0, :2])
    contact_forces = env.contact_sensors[0].data.force_matrix_w
    contact_forces[0, 0, 0, 0] = 1.0
    contact = sample(env._cart_center[0, :2])
    return {
        "joint_pass_independent_order": all(ordered),
        "joint_risk_tracks_closing_cart": bool(
            initial["step_risk"] == 0 and approaching["step_risk"] < 0
            and approaching["nearest_pending_obstacle"] == 0 and receding["step_risk"] == 0
        ),
        "joint_collision_source_flags": bool(
            box["collision_obstacle"] and wall["collision_wall"] and cart["collision_cart"]
            and contact["collision_contact"] and contact["collision_cart"] and contact["collision"]
            and contact["reward_collision"] - cart["reward_collision"] == -10
        ),
    }


def main():
    from isaaclab.app import AppLauncher

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num-envs", type=int, default=2)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--task-file", default=str(REPO / "office_nav/configs/fusion/v1_train.json"))
    parser.add_argument("--fixed-task-index", type=int, default=4)
    parser.add_argument("--joint-contract", action="store_true")
    parser.add_argument("--out", default=str(REPO / "runs/fusion/lab_smoke.json"))
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    if args.num_envs < 2:
        parser.error("The contract smoke requires at least two environments")
    task_stem = Path(args.task_file).stem
    if task_stem == "test" or task_stem.endswith("_test"):
        parser.error("The preparation smoke must not read a frozen test split")
    if args.joint_contract:
        from office_nav.fusion.release import validate_joint_training_files
        from office_nav.fusion.tasks import load_tasks

        train, _ = validate_joint_training_files("a", args.task_file)
        args.fixed_task_index = next(i for i, t in enumerate(load_tasks(train)) if t.id == "V1-T05")
    app_launcher = AppLauncher(args)
    simulation_app = app_launcher.app

    try:
        import torch

        from isaaclab_ext.office_fusion_env_impl import OfficeFusionEnv, OfficeFusionEnvCfg

        cfg = OfficeFusionEnvCfg()
        cfg.seed = args.seed
        cfg.scene.num_envs = args.num_envs
        cfg.task_file = args.task_file
        cfg.fixed_task_index = args.fixed_task_index
        cfg.joint_avoidance = args.joint_contract
        print("FUSION_SMOKE_STAGE create_env", flush=True)
        env = OfficeFusionEnv(cfg=cfg, render_mode=None)
        print("FUSION_SMOKE_STAGE reset", flush=True)
        started = time.perf_counter()
        observations, _ = env.reset()
        print("FUSION_SMOKE_STAGE motion", flush=True)
        policy = observations["policy"]
        shapes = {key: list(value.shape) for key, value in policy.items()}
        finite = {key: bool(torch.isfinite(value).all()) for key, value in policy.items()}

        actions = torch.zeros((env.num_envs, 2), device=env.device)
        forward_progress = []
        reverse_progress = []
        reverse_limit_ok = True
        for index in range(args.steps):
            actions[:, 0] = 0.25 if index < args.steps // 2 else -1.0
            actions[:, 1] = actions[:, 0]
            before = env.robot.data.root_pos_w[:, :2].clone()
            observations, reward, terminated, truncated, extras = env.step(actions)
            after = env.robot.data.root_pos_w[:, :2].clone()
            forward = torch.stack(
                [torch.cos(env.robot.data.heading_w), torch.sin(env.robot.data.heading_w)], dim=-1
            )
            signed = ((after - before) * forward).sum(dim=-1).mean().item()
            if index < args.steps // 2:
                forward_progress.append(signed)
            else:
                reverse_progress.append(signed)
                reverse_speed = (
                    0.0335 * (env.wheel_targets[:, 0] + env.wheel_targets[:, 1]) / 2
                )
                reverse_limit_ok &= bool((reverse_speed >= -0.150001).all())
        elapsed = time.perf_counter() - started
        throughput = args.steps * env.num_envs / elapsed

        print("FUSION_SMOKE_STAGE independent_reset", flush=True)
        history_before = env.lidar_history._history.clone()
        depth_before = env.depth_history._history.clone()
        env._reset_idx(torch.tensor([0], device=env.device))
        independent_reset = bool(
            env._history_dirty[0]
            and not env._history_dirty[1]
            and torch.equal(history_before[1], env.lidar_history._history[1])
            and torch.equal(depth_before[1], env.depth_history._history[1])
        )
        env._get_observations()
        depth_reset_filled = bool(
            torch.allclose(
                env.depth_history._history[0],
                env.depth_history._history[0, 0:1].expand_as(env.depth_history._history[0]),
            )
        )

        print("FUSION_SMOKE_STAGE collision", flush=True)
        env._reset_idx(torch.arange(env.num_envs, device=env.device))
        print("FUSION_SMOKE_STAGE collision_pose", flush=True)
        obstacle_center = env._obstacle_center[0].clone()
        pose = torch.cat(
            [env.robot.data.root_pos_w[0:1], env.robot.data.root_quat_w[0:1]], dim=1
        )
        pose[0, 0] = env.scene.env_origins[0, 0] + obstacle_center[0]
        pose[0, 1] = env.scene.env_origins[0, 1] + obstacle_center[1]
        env.robot.write_root_pose_to_sim(pose, env_ids=torch.tensor([0], device=env.device))
        print("FUSION_SMOKE_STAGE collision_forward", flush=True)
        env.sim.forward()
        print("FUSION_SMOKE_STAGE collision_dones", flush=True)
        collision = bool(env._get_dones()[0][0])
        print(f"FUSION_SMOKE_STAGE collision_result {collision}", flush=True)

        print("FUSION_SMOKE_STAGE success", flush=True)
        env._reset_idx(torch.arange(env.num_envs, device=env.device))
        env._obstacle_active[:] = False
        env._write_obstacles(torch.arange(env.num_envs, device=env.device))
        env._goal_pos[:] = env._local_xy()
        env._goal_yaw[:] = env.robot.data.heading_w
        success = False
        zero = torch.zeros((env.num_envs, 2), device=env.device)
        for _ in range(7):
            _, _, _, _, extras = env.step(zero)
            success |= bool(extras["success"].any())

        print("FUSION_SMOKE_STAGE v1_sensor_contrast", flush=True)
        env._reset_idx(torch.arange(env.num_envs, device=env.device))
        env.sim.render()
        env.scene.update(env.step_dt)
        depth_with = env.camera.data.output["depth"].clone()
        scan_with = env._scan_distances()
        env._obstacle_active[:] = False
        env._write_obstacles(torch.arange(env.num_envs, device=env.device))
        env.sim.render()
        env.scene.update(env.step_dt)
        depth_without = env.camera.data.output["depth"].clone()
        scan_without = env._scan_distances()
        valid = torch.isfinite(depth_with) & torch.isfinite(depth_without)
        depth_change = (depth_with - depth_without).abs()[valid].mean().item()
        lidar_unchanged = bool(torch.allclose(scan_with, scan_without, atol=1e-5))

        checks = {
            "observation_shapes": shapes
            == {
                "depth_history": [env.num_envs, 4, 2, 120, 160],
                "lidar_history": [env.num_envs, 4, 360],
                "state": [env.num_envs, 9],
            },
            "observations_finite": all(finite.values()),
            "signed_wheel_motion": bool(
                sum(forward_progress) > 1e-4 and sum(reverse_progress) < -1e-4
            ),
            "reverse_speed_limit": reverse_limit_ok,
            "independent_reset": independent_reset,
            "depth_reset_filled": depth_reset_filled,
            "v1_collision": collision,
            "exact_success_with_stop_hold": success,
            "v1_depth_changes": depth_change > 1e-4,
            "v1_lidar_unchanged": lidar_unchanged,
        }
        if args.joint_contract:
            checks.update(_joint_reset_and_timeout_checks(env))
            checks.update(_joint_reward_checks(env))
        report = {
            "status": "PASS" if all(checks.values()) else "FAIL",
            "checks": checks,
            "observation_shapes": shapes,
            "observations_finite": finite,
            "throughput_env_steps_per_wall_s": throughput,
            "elapsed_s": elapsed,
            "num_envs": env.num_envs,
            "steps": args.steps,
            "forward_progress_m": sum(forward_progress),
            "reverse_progress_m": sum(reverse_progress),
            "depth_mean_abs_change_m": depth_change,
            "gpu_max_memory_mib": torch.cuda.max_memory_allocated() / 2**20
            if torch.cuda.is_available()
            else 0.0,
            "task_file": args.task_file,
            "test_split_accessed": False,
        }
        output = Path(args.out)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print("FUSION_SMOKE_STAGE report_written", flush=True)
        print(f"LAB_CONTRACT_{report['status']} {json.dumps(checks)}", flush=True)
        env.close()
        if report["status"] != "PASS":
            raise RuntimeError(f"Lab smoke failed; see {output}")
    except BaseException as exc:
        import traceback

        print(f"FUSION_SMOKE_EXCEPTION {type(exc).__name__}: {exc!r}", flush=True)
        traceback.print_exc()
        raise
    finally:
        simulation_app.close()


if __name__ == "__main__":
    main()
else:
    from isaaclab_ext.office_fusion_env_impl import OfficeFusionEnv, OfficeFusionEnvCfg

    __all__ = ["OfficeFusionEnv", "OfficeFusionEnvCfg"]
