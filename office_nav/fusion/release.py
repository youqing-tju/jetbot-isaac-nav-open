"""Training-data guards and reproducible model release manifests."""

import hashlib
import json
import math
import shutil
import tempfile
from dataclasses import asdict
from pathlib import Path

from .contract import ActionContract, FusionConfig, SuccessConfig
from .tasks import CONFIG_DIR, JOINT_STAGE_WEIGHTS, JOINT_TRAIN_FAMILIES, canonical_joint_config_file, load_tasks


def validate_evaluation_file(path):
    path = Path(path)
    if path.suffix != ".json" or not (
        path.stem == "validation" or path.stem.endswith("_validation")
    ):
        raise ValueError(f"Candidate evaluation requires a validation split: {path}")
    return path


def validate_training_files(train_path, validation_path):
    train = Path(train_path)
    validation = Path(validation_path)
    for path in (train, validation):
        if path.stem == "test" or path.stem.endswith("_test"):
            raise ValueError(f"Frozen test split is not allowed during training: {path}")
    if not train.stem.endswith("train"):
        raise ValueError(f"Expected a training split: {train}")
    if not validation.stem.endswith("validation"):
        raise ValueError(f"Expected a validation split: {validation}")
    if train.name[: -len("train.json")] != validation.name[: -len("validation.json")]:
        raise ValueError(f"Mismatched train/validation families: {train}, {validation}")
    return train, validation


def validate_joint_evaluation_file(path: str | Path, *, config_dir: Path = CONFIG_DIR) -> Path:
    name = Path(path).name
    if name not in {f"{role}_validation.json" for role in JOINT_TRAIN_FAMILIES}:
        raise ValueError(f"Joint avoidance requires a canonical validation file: {path}")
    canonical = canonical_joint_config_file(path, config_dir.resolve() / name)
    load_tasks(canonical, expected_split="validation")
    return canonical


def validate_joint_training_files(
    stage: str, train_path: str | Path, *, config_dir: Path = CONFIG_DIR
) -> tuple[Path, dict[str, Path]]:
    if stage not in JOINT_STAGE_WEIGHTS:
        raise ValueError(f"Unknown joint training stage: {stage}")
    root = config_dir.resolve()
    train = canonical_joint_config_file(train_path, root / f"joint_stage_{stage}_train.json")
    load_tasks(train, expected_split="train")
    validation = {
        role: validate_joint_evaluation_file(root / f"{role}_validation.json", config_dir=root)
        for role in JOINT_TRAIN_FAMILIES
    }
    return train, validation


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json_atomic(path: Path, payload: dict) -> None:
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n", dir=path.parent, delete=False) as temporary:
        temporary_path = Path(temporary.name)
        try:
            json.dump(payload, temporary, indent=2, allow_nan=False)
            temporary.write("\n")
            temporary.close()
            temporary_path.replace(path)
        finally:
            temporary_path.unlink(missing_ok=True)


def read_joint_checkpoint(model_path: Path) -> dict:
    model_path = model_path.resolve(strict=True)
    metadata = json.loads((model_path.parent / "checkpoint.json").read_text(encoding="utf-8"))
    step = metadata.get("step")
    if (
        metadata.get("schema_version") != 1
        or metadata.get("mode") != "depth"
        or type(step) is not int
        or step <= 0
        or model_path.name != f"checkpoint_{step}_steps.zip"
        or model_path.parent.name != str(step)
        or model_path.parent.parent.name != "checkpoints"
        or metadata.get("weight_sha256") != sha256_file(model_path)
    ):
        raise ValueError(f"Invalid joint checkpoint identity: {model_path}")
    return metadata


def _verify_joint_release(directory, checkpoint, lineage):
    model = directory / "best.zip"
    expected_sha = checkpoint["weight_sha256"]
    manifest = json.loads((directory / "model_manifest.json").read_text(encoding="utf-8"))
    check = json.loads((directory / "release_check.json").read_text(encoding="utf-8"))
    wheels = check.get("wheel_rad_s", [])
    if (
        sha256_file(model) != expected_sha
        or manifest.get("joint_training") != lineage
        or manifest.get("weight_file") != "best.zip"
        or manifest.get("code_commit") != checkpoint["code_commit"]
        or any(
            doc.get("weight_sha256") != expected_sha or doc.get("mode") != "depth"
            or doc.get("short_training") is not False or doc.get("formal_training_completed") is not True
            for doc in (manifest, check)
        )
        or check.get("status") != "PASS"
        or check.get("depth_gradients_nonzero") != {"cnn": True, "gru": True}
        or len(wheels) != 2 or not all(math.isfinite(value) and abs(value) <= ActionContract().max_wheel_rad_s for value in wheels)
    ):
        raise ValueError(f"Joint release does not match the accepted checkpoint or reload evidence: {directory}")


def publish_joint_release(run_dir, model, checkpoint, acceptance, *, decision, verify):
    if decision != "release" or checkpoint["stage"] != "c" or checkpoint["step"] != checkpoint["segment_target"]:
        raise ValueError("Joint publication requires a qualifying stage C segment endpoint")
    final = run_dir / "release"
    lineage = {**checkpoint, "acceptance_evidence": acceptance}
    if final.exists():
        _verify_joint_release(final, checkpoint, lineage)
        return final / "best.zip"
    with tempfile.TemporaryDirectory(prefix=".release-", dir=run_dir) as directory:
        staging = Path(directory)
        candidate = staging / "best.zip"
        shutil.copyfile(model, candidate)
        write_model_manifest(
            staging, candidate, "depth", checkpoint["code_commit"], short_training=False,
            formal_training_completed=True, joint_training=lineage,
        )
        verify(candidate)
        _verify_joint_release(staging, checkpoint, lineage)
        report_path = staging / "release_check.json"
        report = json.loads(report_path.read_text(encoding="utf-8"))
        write_json_atomic(report_path, {**report, "model": "best.zip"})
        staging.rename(final)
    return final / "best.zip"


def write_model_manifest(
    run_dir,
    model_path,
    mode,
    code_commit,
    short_training=True,
    formal_training_completed=False,
    fine_tuning=None,
    joint_training=None,
):
    if mode not in {"lidar", "depth"}:
        raise ValueError(f"Unsupported model mode: {mode}")
    run_dir = Path(run_dir)
    model_path = Path(model_path)
    if not model_path.is_file():
        raise FileNotFoundError(model_path)
    action = ActionContract()
    fusion = FusionConfig()
    success = SuccessConfig()
    manifest = {
        "schema_version": 2,
        "mode": mode,
        "code_commit": str(code_commit),
        "weight_file": model_path.name,
        "weight_sha256": sha256_file(model_path),
        "short_training": bool(short_training),
        "formal_training_completed": bool(formal_training_completed),
        "map_mode": "B",
        "encoder": {
            "temporal": "shared_cnn_frame_delta_gru" if mode == "depth" else None,
            "frames": fusion.lidar_history,
            "depth_features": 64 if mode == "depth" else 0,
            "lidar_features": 128,
            "state_features": 32,
            "fused_input_features": 224 if mode == "depth" else 160,
            "policy_features": 256,
            "policy_net_arch": [128, 128],
        },
        "inputs": {
            "depth_history": {
                "layout": "N,T,C,H,W; distance+validity",
                "shape": [
                    fusion.lidar_history,
                    2,
                    fusion.image_height,
                    fusion.image_width,
                ],
                "units": "m before normalization",
                "valid_range_m": [fusion.depth_min_m, fusion.depth_max_m],
                "invalid": {"distance": 1.0, "mask": 0.0},
                "annotator": "distance_to_image_plane",
                "order": "old_to_new",
                "reset": "fill_with_first_frame",
                "used_by_policy": mode == "depth",
            },
            "lidar_history": {
                "shape": [fusion.lidar_history, fusion.lidar_bins],
                "order": "old_to_new",
                "reset": "fill_with_first_frame",
                "range_m": fusion.depth_max_m,
            },
            "state": {
                "size": 9,
                "layout": [
                    "goal_distance",
                    "goal_bearing_sin",
                    "goal_bearing_cos",
                    "goal_yaw_error_sin",
                    "goal_yaw_error_cos",
                    "left_wheel_speed",
                    "right_wheel_speed",
                    "previous_left_wheel_command",
                    "previous_right_wheel_command",
                ],
            },
        },
        "action": {
            "layout": ["left_wheel_rad_s", "right_wheel_rad_s"],
            "wheel_radius_m": action.wheel_radius_m,
            "wheel_track_m": action.wheel_track_m,
            "max_wheel_rad_s": action.max_wheel_rad_s,
            "range_rad_s": [-action.max_wheel_rad_s, action.max_wheel_rad_s],
            "control_hz": action.control_hz,
        },
        "success": asdict(success),
    }
    if fine_tuning is not None:
        manifest["fine_tuning"] = dict(fine_tuning)
    if joint_training is not None:
        manifest["joint_training"] = dict(joint_training)
    output = run_dir / "model_manifest.json"
    output.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return output
