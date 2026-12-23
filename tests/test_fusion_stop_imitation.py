import json
from types import SimpleNamespace

import numpy as np
import pytest

from office_nav.fusion.contract import ActionContract, wheel_to_body
from office_nav.fusion.preprocess import encode_state


def test_reference_brakes_turns_and_holds_at_the_final_pose():
    from office_nav.fusion.stop_imitation import stop_reference_action

    state = encode_state(
        [[.18, 0], [.05, 0], [.015, 0], [.012, 0]],
        np.zeros((4, 2)), np.zeros(4), [0, 0, .1, .005],
        np.zeros((4, 2)), np.zeros((4, 2)), goal_is_final=True,
    )
    contract = ActionContract()
    targets = stop_reference_action(state) * contract.max_wheel_rad_s
    moving, slow, turning, holding = [wheel_to_body(*row, contract) for row in targets]
    assert moving[0] > slow[0] > 0
    assert turning[0] == pytest.approx(0.)
    assert turning[1] > 0
    assert holding == (0., 0.)


def test_cached_features_preserve_both_observation_encoder_modes():
    torch = pytest.importorskip("torch")
    stable = pytest.importorskip("gymnasium")
    pytest.importorskip("stable_baselines3")
    from office_nav.fusion.model import FusionFeatureExtractor
    from office_nav.fusion.stop_imitation import cache_sensor_features, merge_sensor_features

    observation = {
        "state": torch.zeros((2, 10)),
        "lidar_history": torch.rand(2, 4, 360),
        "depth_history": torch.rand(2, 4, 2, 32, 40),
    }
    spaces = stable.spaces.Dict({name: stable.spaces.Box(0., 1., tuple(x.shape[1:])) for name, x in observation.items()})
    for mode in ("lidar", "depth"):
        extractor = FusionFeatureExtractor(spaces, mode=mode)
        features = cache_sensor_features(extractor, observation)
        encoded = merge_sensor_features(extractor, features, observation["state"])
        torch.testing.assert_close(encoded, extractor(observation))


def test_relabelled_pose_targets_preserve_the_typed_goal_and_correct_yaw():
    torch = pytest.importorskip("torch")
    from office_nav.fusion.stop_imitation import goal_distance_m, relabel_near_goal

    original = torch.zeros((384, 10))
    original[:, 9] = 1.
    state, wheels = relabel_near_goal(original, torch.Generator().manual_seed(173), continuous=False)
    distance = goal_distance_m(state)
    error = torch.atan2(state[:, 3], state[:, 4])
    in_place = (distance <= .022) & (error.abs() > .04)
    yaw_command = wheels[:, 1] - wheels[:, 0]

    assert torch.all(original[:, :9] == 0.) and torch.all(state[:, 9] == 1.)
    assert in_place.any() and (distance > .055).any()
    assert torch.allclose(wheels[in_place].sum(dim=1), torch.zeros_like(error[in_place]))
    assert torch.all(yaw_command[in_place] * error[in_place] > 0.)


def test_wider_relabel_alignment_removes_conflicting_travel_inside_position_tolerance():
    torch = pytest.importorskip("torch")
    from office_nav.fusion.stop_imitation import goal_distance_m, relabel_near_goal

    original = torch.zeros((4096, 10))
    original[:, 9] = 1.
    kwargs = dict(continuous=False, minimum_turn=.26)
    state, baseline = relabel_near_goal(original, torch.Generator().manual_seed(92), **kwargs)
    wider_state, wider = relabel_near_goal(original, torch.Generator().manual_seed(92),
                                           alignment_distance_m=.029, **kwargs)
    torch.testing.assert_close(state, wider_state, rtol=0., atol=0.)
    distance = goal_distance_m(state)
    yaw = state[:, 3]
    conflict = ((.026 <= distance) & (distance <= .029) & (yaw.abs() > .04)
                & ((baseline[:, 1] - baseline[:, 0]) * yaw < 0.))
    assert conflict.any()
    torch.testing.assert_close(wider[conflict].sum(dim=1), torch.zeros_like(yaw[conflict]))
    assert torch.all((wider[conflict, 1] - wider[conflict, 0]) * yaw[conflict] > 0.)
    unchanged = (distance <= .021) | (distance >= .042)
    torch.testing.assert_close(wider[unchanged], baseline[unchanged], rtol=0., atol=0.)


def test_reference_can_turn_from_a_small_yaw_error_after_the_robot_has_stopped():
    from office_nav.fusion.stop_imitation import stop_reference_action

    state = encode_state(
        [[.014, 0], [.014, 0]], np.zeros((2, 2)), np.zeros(2), [.043, .005],
        np.zeros((2, 2)), np.zeros((2, 2)), goal_is_final=True,
    )
    contract = ActionContract()
    targets = stop_reference_action(state, minimum_turn=.26) * contract.max_wheel_rad_s
    turn, hold = [wheel_to_body(*row, contract) for row in targets]
    assert turn == pytest.approx((0., .26))
    assert hold == (0., 0.)


def test_stalled_robot_can_align_in_place_inside_the_position_contract():
    from office_nav.fusion.stop_imitation import stop_reference_action

    state = encode_state([[.026, 0]], [[0, 0]], [0], [.05], [[0, 0]], [[0, 0]], goal_is_final=True)
    contract = ActionContract()
    default = stop_reference_action(state, minimum_turn=.26) * contract.max_wheel_rad_s
    wider = stop_reference_action(state, minimum_turn=.26, alignment_distance_m=.029) * contract.max_wheel_rad_s
    assert wheel_to_body(*default[0], contract)[0] > 0.
    assert wheel_to_body(*wider[0], contract) == pytest.approx((0., .26))


class _CapturePolicy:
    def __init__(self, action):
        self.action = action
        self.features_extractor = None

    def set_training_mode(self, enabled):
        assert not enabled

    def obs_to_tensor(self, obs):
        import torch
        return ({"state": torch.from_numpy(obs["state"])},)


class _CaptureEnv:
    num_envs = 2

    def __init__(self, *, collisions, end_tick):
        self.unwrapped = self
        self.cfg = SimpleNamespace()
        self.scenarios = SimpleNamespace(slot_layouts=["layout", "layout"])
        self.actions = []
        self.collisions = collisions
        self.end_tick = end_tick
        self.stall_heading = None

    def reset(self):
        self.actions.clear()
        return {"state": np.zeros((2, 10), dtype=np.float32)}

    def step(self, actions):
        self.actions.append(actions.copy())
        tick = len(self.actions)
        end = tick >= self.end_tick
        rows = [dict(task_index=i, success=end and not self.collisions[i], collision=end and self.collisions[i],
                     timeout=False, stopped=end, goal_is_final=True, position_error_m=.15 if end else .5,
                     heading_error_rad=0., hold_s=.5 if end and not self.collisions[i] else 0.,
                     min_clearance_m=.1, steps=tick, actual_linear_mps=0., actual_angular_rad_s=0.,
                     collision_obstacle=end and self.collisions[i]) for i in range(2)]
        if self.stall_heading is not None and not end:
            for row in rows:
                row.update(position_error_m=.02, heading_error_rad=self.stall_heading, stopped=True)
        state = np.zeros((2, 10), dtype=np.float32)
        state[:, 5:7] = actions
        return {"state": state}, None, [end, end], rows


@pytest.fixture
def capture_policies(monkeypatch):
    torch = pytest.importorskip("torch")
    from office_nav.fusion import stop_imitation

    monkeypatch.setattr(stop_imitation, "cache_sensor_features", lambda _, obs: obs["state"][:, 5:7])
    monkeypatch.setattr(stop_imitation, "fit_action_mean", lambda policy, cached, state: torch.full_like(cached, policy.action))
    return SimpleNamespace(policy=_CapturePolicy(.2)), SimpleNamespace(policy=_CapturePolicy(.8))


def test_box_recovery_keeps_teacher_labels_for_successful_student_roll_in(capture_policies):
    from isaaclab_ext.collect_stop_imitation import collect

    teacher, student = capture_policies
    env = _CaptureEnv(collisions=(False, True), end_tick=50)
    tasks = [dict(id=f"box-{i}", layout_id="layout", family="box") for i in range(2)]
    args = SimpleNamespace(kind="retention", seed=414, max_ticks=50, stride=1, require_safe_arrival=True)
    samples, rows = collect(args, env, teacher, tasks, [0, 1], student=student)

    assert 10 <= rows[0]["roll_in_ticks"] <= 45
    assert rows[0]["safe_arrival"] and not rows[1]["safe_arrival"]
    assert rows[1]["collision_sources"] == ["obstacle"]
    assert {sample[4] for sample in samples} == {"box-0"}
    np.testing.assert_allclose(samples[1][1], [.8, .8])
    np.testing.assert_allclose(samples[1][2], [.2, .2])
    np.testing.assert_allclose(samples[1][6], [.8, .8])
    np.testing.assert_allclose(env.actions[rows[0]["roll_in_ticks"]][0], [.2, .2])


def test_stop_replay_executes_the_reference_policy_and_keeps_real_dwell(capture_policies):
    from isaaclab_ext.collect_stop_imitation import collect

    teacher, _ = capture_policies
    env = _CaptureEnv(collisions=(False, True), end_tick=3)
    tasks = [dict(id=f"stop-{i}", layout_id="layout", family="stop") for i in range(2)]
    args = SimpleNamespace(kind="reference", seed=414, max_ticks=3, stride=1, require_safe_arrival=False)
    samples, _ = collect(args, env, teacher, tasks, [0, 1], reference_policy=True)

    assert len(samples) == 3
    assert [sample[3] for sample in samples] == [False, False, True]
    assert {sample[4] for sample in samples} == {"stop-0"}
    np.testing.assert_allclose(env.actions, .2)


def test_retention_draw_can_fix_the_share_of_extra_replay():
    torch = pytest.importorskip("torch")
    pytest.importorskip("stable_baselines3")
    from isaaclab_ext.fit_stop_imitation import draw_retention

    generator = torch.Generator().manual_seed(415)
    indices = draw_retention(generator, 600, 900, 192, 96)
    assert len(indices) == 192
    assert int((indices < 600).sum()) == 96
    assert int((indices >= 900).sum()) == 0


def test_anchoring_only_original_replay_keeps_new_box_labels(monkeypatch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("stable_baselines3")
    from isaaclab_ext import fit_stop_imitation

    monkeypatch.setattr(fit_stop_imitation, "fit_action_mean", lambda policy, features, state: features)
    coordinates = torch.tensor([[.2, .2], [.3, .3], [.4, .4]])
    actions = torch.zeros((3, 2))
    replay = {"features": coordinates, "state": coordinates, "action": actions}
    fit_stop_imitation.anchor_replay_actions(None, replay, 2)
    torch.testing.assert_close(actions, torch.tensor([[.2, .2], [.3, .3], [0., 0.]]))


def test_wider_actor_starts_with_identical_policy_and_value_outputs(tmp_path):
    torch = pytest.importorskip("torch")
    stable = pytest.importorskip("stable_baselines3")
    from isaaclab_ext.fit_stop_imitation import widen_actor

    model = stable.PPO("MlpPolicy", "CartPole-v1", n_steps=8, batch_size=8, seed=41, device="cpu",
                       policy_kwargs={"net_arch": {"pi": [8, 8], "vf": [6, 6]}})
    try:
        obs = torch.randn(9, 4)
        with torch.no_grad():
            logits = model.policy.get_distribution(obs).distribution.logits
            values = model.policy.predict_values(obs)
        widen_actor(model, 16, seed=71)
        path = tmp_path / "wider.zip"
        model.save(path)
        restored = stable.PPO.load(path, device="cpu")
        with torch.no_grad():
            torch.testing.assert_close(restored.policy.get_distribution(obs).distribution.logits, logits)
            torch.testing.assert_close(restored.policy.predict_values(obs), values)
        assert restored.policy.mlp_extractor.latent_dim_pi == 16
        assert restored.policy.mlp_extractor.latent_dim_vf == 6
    finally:
        model.get_env().close()


def test_stop_recovery_waits_for_a_stationary_out_of_tolerance_pose(capture_policies):
    from isaaclab_ext.collect_stop_imitation import collect

    teacher, student = capture_policies
    env = _CaptureEnv(collisions=(False, False), end_tick=12)
    env.stall_heading = .05
    tasks = [dict(id=f"stop-{i}", layout_id="layout", family="stop") for i in range(2)]
    args = SimpleNamespace(kind="reference", seed=414, max_ticks=12, stride=1, require_safe_arrival=False,
                           roll_in_to_stall=True, minimum_turn=.26)
    samples, rows = collect(args, env, teacher, tasks, [0, 1], student=student)

    np.testing.assert_allclose(env.actions[:5], .8)
    assert not np.allclose(env.actions[5], .8)
    assert all(row["roll_in_ticks"] == 5 for row in rows)
    assert all(sample[5] >= 5 for sample in samples)
    assert sum(sample[3] for sample in samples) == 2


def test_training_uses_only_the_matching_box_routes(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("stable_baselines3")
    from isaaclab_ext.fit_stop_imitation import load_replay
    from office_nav.fusion.release import sha256_file

    replay = tmp_path / "replay.npz"
    np.savez_compressed(replay, state=np.zeros((3, 10)), features=np.zeros((3, 192)),
                        action=np.zeros((3, 2)), dwell=np.zeros(3), task_id=["a", "b", "a"])
    (tmp_path / "result.json").write_text(json.dumps({
        "kind": "retention", "split": "train", "parent_sha256": "parent", "continuous_final_bearing": False,
        "replay_sha256": sha256_file(replay), "samples": 3,
    }), encoding="utf-8")

    selected, _ = load_replay(tmp_path, "retention", "parent", False, task_ids=["a"])
    assert len(selected["state"]) == 2
    with pytest.raises(ValueError, match="selected training tasks"):
        load_replay(tmp_path, "retention", "parent", False, task_ids=["c"])


def test_box_reference_travels_to_the_bend_before_turning_and_aligns_at_goal():
    from office_nav.fusion.box_imitation import BoxPathReference

    contract = ActionContract()
    teacher = BoxPathReference([[(0., 0.), (1., 0.), (1., 1.)]], [np.pi / 2])

    def command(xy, heading):
        actions = teacher.actions(np.array([xy]), np.array([heading]))
        return wheel_to_body(*(actions[0] * contract.max_wheel_rad_s), contract)

    assert command((.75, 0.), 0.) == pytest.approx((.16, 0.))
    linear, angular = command((.98, 0.), 0.)
    assert linear < .001 and angular > .5
    assert command((1., .50), np.pi / 2) == pytest.approx((.16, 0.))
    assert command((1., .99), np.pi / 2 - .06) == pytest.approx((0., .26))


def test_wall_recovery_samples_fast_large_bearing_approaches_only_in_guided_mode():
    from office_nav.fusion.box_imitation import needs_wall_turn_recovery

    state = np.zeros((5, 10))
    state[:, 1] = np.sin([.72, -.68, .31, .78, -.78])
    state[:, 2] = np.cos([.72, -.68, .31, .78, -.78])
    state[3, 9] = 1
    clearance = np.array([.75, .74, .75, .7, 1.3])
    fast = np.full((5, 2), .85)
    assert needs_wall_turn_recovery(clearance, state, fast).tolist() == [True, True, False, False, False]
    assert not needs_wall_turn_recovery(clearance, state, fast * .3).any()


def test_matched_depth_loss_uses_turn_difference_at_equal_policy_state():
    import torch

    from isaaclab_ext.fit_stop_imitation import paired_turn_loss

    expected = torch.tensor([[[-.13, .13], [.14, -.14]]])
    # Common steering bias cancels between the two views.
    shifted = expected + torch.tensor([-.03, .03])
    torch.testing.assert_close(paired_turn_loss(shifted, expected), torch.zeros(()))
    assert paired_turn_loss(torch.zeros_like(expected), expected).item() > .05


def test_box_roll_in_switch_requires_nearby_disagreement_or_low_clearance():
    from office_nav.fusion.box_imitation import needs_box_recovery

    distance = np.array([.70, .60, .60, .29, .5, .60])
    reference = np.zeros((len(distance), 2))
    student = np.array([[.5, .5], [.12, -.11], [.01, -.01], [.0, .0], [-.3, .2], [0., .07]])
    assert needs_box_recovery(distance, reference, student).tolist() == [False, True, False, True, True, False]
