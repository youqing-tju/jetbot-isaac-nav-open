from isaaclab_ext.train_randomized_fusion import episode_row


def test_episode_records_measured_reward_terms_including_disabled_smoothness():
    tasks = [{"id": "box-1", "layout_id": "test", "family": "box"}]
    info = dict(task_index=0, success=False, collision=False, timeout=True, stopped=False,
                goal_is_final=False, steps=20, position_error_m=1., heading_error_rad=0.,
                hold_s=0., min_clearance_m=.3, actual_linear_mps=.1, actual_angular_rad_s=.01,
                reward_progress=1.3, reward_time=-.4, reward_smoothness=0., reward_box_risk=-.25)

    assert episode_row(info, tasks)["reward_components"] == {
        "progress": 1.3, "time": -.4, "smoothness": 0., "box_risk": -.25,
    }
