"""Generate fast roll-in lidar examples for cart-yield imitation."""

import torch

from office_nav.fusion.cart_yield_policy import cart_range_features


def ray_range(center_x, center_y, theta, half_x, half_y):
    """Intersect planar rays with an axis-aligned rectangle."""
    cos = theta.cos()
    sin = theta.sin()
    cos = torch.where(cos.abs() < 1e-6, 1e-6, cos)
    sin = torch.where(sin.abs() < 1e-6, 1e-6, sin)
    a, b = (center_x - half_x) / cos, (center_x + half_x) / cos
    c, d = (center_y - half_y) / sin, (center_y + half_y) / sin
    first = torch.maximum(torch.minimum(a, b), torch.minimum(c, d))
    last = torch.minimum(torch.maximum(a, b), torch.maximum(c, d))
    return torch.where((last >= first) & (last > 0), first.clamp_min(0.), 12.)


def make_cart_motion_examples(count, rng, features_for=cart_range_features):
    """Vary how quickly the agent rolls toward crossing and departing carts."""
    def uniform(lo, hi):
        return lo + (hi - lo) * torch.rand(count, 1, 1, generator=rng)

    backward = torch.arange(3, -1, -1).view(1, 4, 1) * .1
    bearings = torch.arange(360).view(1, 1, -1) * (torch.pi / 180) - torch.pi
    heading = uniform(-.38, .38)
    theta = bearings + heading
    cart_x = uniform(.44, 1.36)
    lateral = uniform(.04, .88)
    side_sign = torch.where(uniform(0., 1.) > .5, 1., -1.)
    lateral_velocity = uniform(-.45, .40)
    speed = uniform(.05, .268)
    half_x = uniform(.27, .36)
    half_y = uniform(.18, .24)
    lateral_history = (lateral - lateral_velocity * backward) * side_sign
    ahead_history = cart_x + speed * backward
    cart_ranges = ray_range(ahead_history, lateral_history, theta, half_x, half_y)

    sine = theta.sin()
    left, right = uniform(.17, .86), uniform(.17, .86)
    static_ranges = torch.where(sine >= 0, left, right) / sine.abs().clamp_min(1e-5)
    lidar = torch.minimum(cart_ranges, static_ranges).clamp(0., 12.) / 12.
    state = torch.zeros(count, 10)
    state[:, 1] = -heading.flatten().sin()
    state[:, 2] = heading.flatten().cos()
    state[:, 5:9] = speed.view(-1, 1) / .268

    nose_clearance = cart_x - half_x - .12
    arrival = (nose_clearance / speed).clamp(.10, 2.4)
    predicted_lateral = (lateral + lateral_velocity * arrival).clamp_min(0.)
    waiting = ((predicted_lateral < half_y + .15) & (nose_clearance < .80)).flatten()
    braking_speed = ((nose_clearance.flatten() - .25) * .52).clamp(0., .16)
    supervised_action = (braking_speed / .268).unsqueeze(1).expand(-1, 2)
    features = features_for(lidar, state)
    return features[waiting], features[~waiting], supervised_action[waiting]
