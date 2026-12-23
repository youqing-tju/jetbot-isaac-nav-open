"""Validate the JSON report produced by the two-environment Lab smoke."""

import argparse
import json
from pathlib import Path


REQUIRED = (
    "observation_shapes",
    "observations_finite",
    "signed_wheel_motion",
    "reverse_speed_limit",
    "independent_reset",
    "depth_reset_filled",
    "v1_collision",
    "exact_success_with_stop_hold",
    "v1_depth_changes",
    "v1_lidar_unchanged",
)
JOINT_REQUIRED = (
    "joint_visual_resize_after_hidden",
    "joint_other_slot_history_unchanged",
    "joint_timeout_counts_actual_steps",
    "joint_timeout_terminal_observation",
    "joint_timeout_reset_first_frame",
    "joint_collision_before_timeout",
    "joint_success_before_timeout",
    "joint_pass_independent_order",
    "joint_risk_tracks_closing_cart",
    "joint_collision_source_flags",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--joint", action="store_true")
    args = parser.parse_args()
    report = json.loads(args.report.read_text(encoding="utf-8"))
    required = REQUIRED + JOINT_REQUIRED if args.joint else REQUIRED
    failed = [name for name in required if report.get("checks", {}).get(name) is not True]
    if report.get("test_split_accessed", True):
        failed.append("test_split_accessed")
    if failed:
        raise SystemExit(f"LAB_CONTRACT_FAIL {failed}; report={args.report}")
    print(
        "LAB_CONTRACT_PASS "
        f"envs={report['num_envs']} steps={report['steps']} "
        f"throughput={report['throughput_env_steps_per_wall_s']:.3f} env_step/s "
        f"gpu_max={report['gpu_max_memory_mib']:.1f}MiB"
    )


if __name__ == "__main__":
    main()
