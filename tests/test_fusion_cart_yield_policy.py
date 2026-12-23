import pytest
import torch


def test_cart_correction_leaves_final_and_untriggered_guidance_unchanged():
    from office_nav.fusion.cart_yield_policy import CartYieldHead

    head = CartYieldHead(8, [4], torch.nn.ReLU, 2, 12)
    packed = torch.randn(3, 17 + 12)
    packed[:, 16] = torch.tensor([0., 1., 0.])
    with torch.no_grad():
        head.correction[-1].weight.zero_()
        head.correction[-1].bias.copy_(torch.tensor([3., .2, -.3]))
        baseline = head.route_mean(packed)
        head.activation_logit.fill_(5.)
        torch.testing.assert_close(head.forward_actor(packed), baseline, rtol=0, atol=0)
        head.activation_logit.fill_(0.)
        actions = head.forward_actor(packed)
        torch.testing.assert_close(actions[1], baseline[1], rtol=0, atol=0)
        torch.testing.assert_close(actions[0], torch.tensor([.2, -.3]).tanh())



def test_range_summary_uses_scene_geometry_in_robot_coordinates():
    from office_nav.fusion.cart_yield_policy import cart_range_features

    lidar = torch.ones(2, 4, 360)
    lidar[0, -1, 180] = .45 / 12.
    lidar[0, -1, 0] = .20 / 12.
    lidar[1, -1, 215] = .50 / 12.
    state = torch.zeros(2, 10)
    ranges = cart_range_features(lidar, state)[:, :28].reshape(2, 4, 7)
    assert ranges[0, -1, 3].item() == pytest.approx(.45 / 1.6)
    assert ranges[1, -1, 5].item() == pytest.approx(.5 * torch.cos(torch.deg2rad(torch.tensor(35.))).item() / 1.6)
    assert torch.all(ranges[:, :-1] == 1)


def test_cart_braking_preserves_guided_curvature_and_does_not_override_reverse_or_final():
    from office_nav.fusion.cart_yield_policy import CartSpeedYieldHead

    head = CartSpeedYieldHead(8, [4], torch.nn.ReLU, 2, 12)
    packed = torch.zeros(3, 17 + 12)
    packed[2, 16] = 1
    base = torch.tensor([[.8, .4], [-.5, -.1], [.6, -.2]])
    head.route_mean = lambda features: base
    with torch.no_grad():
        head.correction[-1].weight.zero_()
        command = torch.tensor([-.6, .8])
        head.correction[-1].bias.copy_(torch.cat((torch.tensor([2.]), command.atanh())))
        factor = command.mean() / base[0].mean()
        torch.testing.assert_close(head.forward_actor(packed)[0], base[0] * factor)
        torch.testing.assert_close(head.forward_actor(packed)[1:], base[1:])
        head.activation_logit.fill_(3.)
        torch.testing.assert_close(head.forward_actor(packed), base)
