import pytest


def test_validation_scores_cover_every_frozen_task_and_preserve_pose_results():
    from office_nav.fusion.randomized_results import summarize_episodes

    tasks = [{"id": "stop-1", "family": "stop"}, {"id": "cart-1", "family": "cart"},
             {"id": "cart-2", "family": "cart"}]
    episodes = [
        {"task_id": "stop-1", "success": True, "collision": False, "timeout": False,
         "position_error_m": .015, "heading_error_rad": .01, "hold_s": .5},
        {"task_id": "cart-1", "success": False, "collision": True, "timeout": False},
        {"task_id": "cart-2", "success": False, "collision": False, "timeout": True},
    ]
    result = summarize_episodes(tasks, episodes)
    assert result["macro_success"] == .5
    assert result["outcomes"] == {"success": 1, "collision": 1, "timeout": 1}
    assert result["families"]["cart"]["episodes"] == 2
    with pytest.raises(ValueError, match="exactly one"):
        summarize_episodes(tasks, episodes[:-1])
