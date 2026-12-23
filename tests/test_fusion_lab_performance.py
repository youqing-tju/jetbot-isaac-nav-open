import json


def test_only_a_verified_benchmark_can_be_the_throughput_winner(tmp_path):
    from office_nav.fusion.lab_performance import summarize_profiles

    for slots, fps, memory in ((128, 355.0, 8700), (192, 451.2, 11480)):
        name = f"slots-{slots}"
        directory = tmp_path / name
        directory.mkdir()
        (directory / "result.json").write_text(json.dumps({
            "num_envs": slots, "execution": "train", "steps": 21504, "environment_steps_per_s": fps,
        }))
        (directory / "final.zip").write_bytes(b"checkpoint")
        (tmp_path / f"{name}.gpu.csv").write_text(f"6000, 41\n{memory}, 70\n")
    failed = tmp_path / "slots-256"
    failed.mkdir()
    (failed / "error.txt").write_text("CUDA out of memory")
    (tmp_path / "slots-256.gpu.csv").write_text("16120, 99\n")

    result = summarize_profiles(tmp_path)
    assert result["selected_envs"] == 192
    assert result["cases"][1]["peak_gpu_memory_mib"] == 11480
    assert result["cases"][2]["status"] == "incomplete"
