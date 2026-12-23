import numpy as np
import pytest

from office_nav.fusion.preprocess import encode_state


def test_goal_kind_is_separate_and_far_distances_remain_distinct():
    inputs = ([14, 0], [0, 0], 0, 0, [0, 0], [0, 0])
    old = encode_state(*inputs)
    tracking = encode_state(*inputs, goal_is_final=False)
    final = encode_state(*inputs, goal_is_final=True)
    farther = encode_state([17, 0], *inputs[1:], goal_is_final=True)

    assert old.shape == (9,) and old[0] == 1
    assert tracking.shape == final.shape == (10,)
    assert np.array_equal(tracking[:-1], final[:-1])
    assert tracking[-1] == 0 and final[-1] == 1
    assert tracking[0] < farther[0] < 1


def test_torch_and_numpy_encode_the_same_goal_batches():
    pytest.importorskip("torch")
    from office_nav.fusion.torch_preprocess import encode_state as torch_encode

    inputs = ([[11, 3], [16, 2]], [[0, 0], [0.7, 2]], [.4, .5], [1, -.2],
              [[1, 2], [3, 4]], [[2, 3], [4, 5]])
    expected = encode_state(*inputs, goal_is_final=[False, True])
    assert np.allclose(expected, torch_encode(*inputs, goal_is_final=[False, True]).numpy(), atol=1e-6)


def test_final_bearing_is_continuous_through_the_goal():
    inputs = (
        np.zeros((5, 2)), [[-.001, 0], [.001, 0], [0, 0], [-.001, 0], [-.15, 0]],
        np.zeros(5), np.zeros(5), np.zeros((5, 2)), np.zeros((5, 2)),
    )
    finals = [True, True, True, False, True]
    original = encode_state(*inputs, goal_is_final=finals)
    encoded = encode_state(*inputs, goal_is_final=finals, continuous_final_bearing=True)

    assert encoded[:3, 2] == pytest.approx([.001 / .12, -.001 / .12, 0.])
    assert np.array_equal(encoded[3:], original[3:])
    assert np.array_equal(encoded[:, 0], original[:, 0])
    assert np.array_equal(encoded[:, 3:], original[:, 3:])


def test_torch_and_numpy_match_with_continuous_final_bearing():
    pytest.importorskip("torch")
    from office_nav.fusion.torch_preprocess import encode_state as torch_encode

    inputs = (
        [[0, 0], [.03, .05], [0, 0]], [[.002, -.012], [-.014, .032], [.001, 0]],
        [.7, -1.1, .5], [.4, .5, -.5], [[0, 1], [2, 0], [0, 0]],
        [[1, 0], [0, -1], [1, 1]],
    )
    kwargs = {"goal_is_final": [True, True, False], "continuous_final_bearing": True}

    assert np.allclose(encode_state(*inputs, **kwargs), torch_encode(*inputs, **kwargs).numpy(), atol=1e-6)


def test_lookahead_does_not_jump_across_wall_and_terminal_is_latched():
    torch = pytest.importorskip("torch")
    from office_nav.fusion.route_guidance import RouteGuide

    guide = RouteGuide([[[0, 0], [3, 0], [3, 0.8], [0, 0.8]]], [1.57], device="cpu")
    ids = torch.tensor([0])
    xy = torch.tensor([[0.05, 0.73]])
    target, heading, terminal, progress = guide.select(ids, xy, torch.zeros(1), torch.zeros(1, dtype=torch.bool))
    assert not terminal.item()
    assert target[0, 0] > 0.3 and target[0, 1] == 0.0
    assert progress.item() < 0.8

    terminal_target, yaw, terminal, progress = guide.select(
        ids, xy, torch.tensor([6.6]), torch.zeros(1, dtype=torch.bool)
    )
    assert terminal.item() and yaw.item() == pytest.approx(1.57)
    assert terminal_target[0].tolist() == pytest.approx([0, 0.8])
    _, _, terminal, _ = guide.select(ids, torch.tensor([[0.8, 0.8]]), progress, terminal)
    assert terminal.item()


def test_warm_start_copies_legacy_features_and_zeroes_new_goal_column():
    torch = pytest.importorskip("torch")
    from office_nav.fusion.model import adapt_goal_state_parameters

    key = "features_extractor.state_encoder.0.weight"
    parent = {key: torch.randn(32, 9), "action_net.bias": torch.randn(2)}
    target = {key: torch.zeros(32, 10), "action_net.bias": torch.zeros(2)}
    migrated = adapt_goal_state_parameters(parent, target)
    assert torch.equal(migrated[key][:, :9], parent[key])
    assert not torch.count_nonzero(migrated[key][:, 9])
    assert torch.equal(migrated["action_net.bias"], parent["action_net.bias"])


def test_guided_endpoint_uses_approach_bearing_until_the_final_pose_latches():
    torch = pytest.importorskip("torch")
    from office_nav.fusion.route_guidance import RouteGuide

    guide = RouteGuide([[[0, 0], [3, 0]]], [.60], device="cpu")
    ids = torch.zeros(3, dtype=torch.long)
    xy = torch.tensor([[3., .8], [1., .8], [3., .2]])
    target, heading, final, _ = guide.select(
        ids, xy, torch.tensor([2.9, 1., 2.9]), torch.zeros(3, dtype=torch.bool),
    )
    torch.testing.assert_close(target, torch.tensor([[3., 0.], [1.6, 0.], [3., 0.]]))
    assert final.tolist() == [False, False, True]
    assert heading.tolist() == pytest.approx([-np.pi / 2, 0., .60])


def test_lookahead_approach_bearing_recovers_cross_track_error_near_a_turn():
    torch = pytest.importorskip("torch")
    from office_nav.fusion.route_guidance import RouteGuide

    guide = RouteGuide([[[0, 0], [1, 0], [1, 1]]], [0.], device="cpu")
    target, heading, final, _ = guide.select(
        torch.zeros(1, dtype=torch.long), torch.tensor([[1.3, .15]]),
        torch.tensor([1.1]), torch.zeros(1, dtype=torch.bool),
    )
    torch.testing.assert_close(target, torch.tensor([[1., .75]]))
    assert not final.item()
    assert heading.item() == pytest.approx(np.arctan2(.60, -.30))


def test_long_routes_use_approach_bearing_on_straights_without_changing_short_routes():
    torch = pytest.importorskip("torch")
    from office_nav.fusion.route_guidance import RouteGuide

    guide = RouteGuide([[[0, 0], [3, 0]], [[0, 0], [12, 0]]], [.1, .1], device="cpu")
    target, yaw, final, _ = guide.select(
        torch.arange(2), torch.tensor([[1., .45], [1., .45]]), torch.ones(2),
        torch.zeros(2, dtype=torch.bool),
    )
    torch.testing.assert_close(target, torch.tensor([[1.6, 0.], [1.6, 0.]]))
    assert not final.any()
    assert yaw.tolist() == pytest.approx([0., -np.arctan2(.45, .60)])


def test_long_route_rejoins_before_looking_ahead_around_a_bend():
    torch = pytest.importorskip("torch")
    from office_nav.fusion.route_guidance import RouteGuide

    guide = RouteGuide([[[0, 0], [5, 0], [5, 5], [7, 5]]], [0.], device="cpu")
    xy = torch.tensor([[5.22, .20]])
    goal, yaw, final, progress = guide.select(
        torch.zeros(1, dtype=torch.long), xy, torch.tensor([5.15]), torch.zeros(1, dtype=torch.bool),
    )
    torch.testing.assert_close(goal, torch.tensor([[5., .20]]))
    torch.testing.assert_close(yaw, torch.atan2(goal[:, 1] - xy[:, 1], goal[:, 0] - xy[:, 0]))
    assert not final.item()
    assert progress.item() == pytest.approx(5.20)
