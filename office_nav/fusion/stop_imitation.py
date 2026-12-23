"""Training-only reference actions and frozen sensor features for PPO imitation."""

import math

import numpy as np
import torch

from .contract import ActionContract, TERMINAL_BEARING_RADIUS_M


REFERENCE_ALIGNMENT_M = .022


def goal_distance_m(state):
    ratio = state[..., 0]
    return 12.0 * ratio / (1.0 - ratio)


def stop_reference_action(state, contract: ActionContract = ActionContract(), *, minimum_turn=0.,
                          alignment_distance_m=REFERENCE_ALIGNMENT_M):
    """Approach a nearby unobstructed goal, align, then command a hold."""
    distance = goal_distance_m(state)
    bearing = np.arctan2(state[:, 1], state[:, 2])
    yaw_error = np.arctan2(state[:, 3], state[:, 4])
    direction = np.where(np.cos(bearing) >= 0.0, 1.0, -1.0)
    travel_error = np.arctan2(direction * np.sin(bearing), direction * np.cos(bearing))
    align = distance <= alignment_distance_m
    travel_speed = np.minimum(.11, .9 * np.maximum(distance - .009, 0.0)) * np.cos(travel_error)
    linear = np.where(align, 0.0, direction * travel_speed)
    correction = np.sign(yaw_error) * np.maximum(2.5 * np.abs(yaw_error), minimum_turn)
    angular = np.where(align, correction, 2.0 * travel_error)
    angular = np.where(align & (np.abs(yaw_error) <= math.radians(.8)), 0.0, angular)
    differential = np.clip(angular, -.6, .6) * contract.wheel_track_m / 2.0
    scale = contract.wheel_radius_m * contract.max_wheel_rad_s
    return (np.stack((linear - differential, linear + differential), axis=1) / scale).astype(np.float32)


def relabel_near_goal(state, generator, *, continuous, minimum_turn=0., alignment_distance_m=REFERENCE_ALIGNMENT_M):
    """Pair real training sensor frames with alternate nearby goal poses."""
    u = torch.rand((len(state), 6), generator=generator, device=state.device)
    distance = torch.where(u[:, 0] < .52, .002 + .022 * u[:, 1], .024 + .156 * u[:, 1].square())
    bearing = (u[:, 2] - .5) * math.tau
    yaw_range = torch.where(u[:, 3] < .30, .025, torch.where(u[:, 3] < .78, .25, .80))
    yaw = (u[:, 4] * 2.0 - 1.0) * yaw_range
    bearing_scale = (distance / TERMINAL_BEARING_RADIUS_M).clamp_max(1.) if continuous else 1.
    relabeled = state.clone()
    relabeled[:, :5] = torch.stack((
        distance / (distance + 12.), bearing.sin() * bearing_scale, bearing.cos() * bearing_scale,
        yaw.sin(), yaw.cos(),
    ), dim=1)
    relabeled[:, 5:9] *= (.3 + .7 * u[:, 5, None])

    direction = torch.where(bearing.cos() >= 0., 1., -1.)
    travel_error = torch.atan2(direction * bearing.sin(), direction * bearing.cos())
    blend = ((distance - alignment_distance_m) / .012).clamp(0., 1.)
    approach = direction * (1.20 * distance).clamp_max(.13) * travel_error.cos().clamp_min(0.).square()
    deadband = math.radians(.8 if minimum_turn else .45)
    yaw_error = (yaw.abs() - deadband).clamp_min(0.)
    align = torch.where(yaw_error > 0., yaw.sign() * (4.5 * yaw_error).clamp_min(minimum_turn), 0.)
    linear = blend * approach
    angular = torch.lerp(align.clamp(-1.1, 1.1), (3.5 * travel_error).clamp(-1.1, 1.1), blend)
    contract = ActionContract()
    differential = angular * contract.wheel_track_m / 2.
    wheel_scale = contract.wheel_radius_m * contract.max_wheel_rad_s
    return relabeled, torch.stack((linear - differential, linear + differential), dim=1) / wheel_scale


def cache_sensor_features(encoder, observations):
    lidar = encoder.lidar_encoder(observations["lidar_history"].float())
    if encoder.mode == "depth":
        depth = encoder.depth_temporal(observations["depth_history"].float())
        return torch.cat((lidar, depth), dim=1)
    return lidar


def merge_sensor_features(encoder, sensor_features, state):
    lidar_size = encoder.lidar_encoder[-2].out_features
    state_features = encoder.state_encoder(state.float())
    inputs = (sensor_features[:, :lidar_size], state_features, sensor_features[:, lidar_size:])
    return encoder.output(torch.cat(inputs, dim=1))


def fit_action_mean(policy, sensor_features, state):
    fused = merge_sensor_features(policy.features_extractor, sensor_features, state)
    return policy.action_net(policy.mlp_extractor.forward_actor(fused))


def same_sensor_weights(first, second):
    prefixes = ("lidar_encoder.", "depth_temporal.")
    source = {name: weight for name, weight in first.state_dict().items() if name.startswith(prefixes)}
    target = {name: weight for name, weight in second.state_dict().items() if name.startswith(prefixes)}
    return source.keys() == target.keys() and all(torch.equal(value, target[name]) for name, value in source.items())
