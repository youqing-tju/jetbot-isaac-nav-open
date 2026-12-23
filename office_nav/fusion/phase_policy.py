"""One PPO actor with goal-conditioned heads and shared sensor encoders."""

from copy import copy, deepcopy

import torch
from stable_baselines3.common.policies import MultiInputActorCriticPolicy
from stable_baselines3.common.torch_layers import MlpExtractor
from torch import nn

from .model import FusionFeatureExtractor
from .stop_imitation import cache_sensor_features, same_sensor_weights


class GoalPhaseFeatures(FusionFeatureExtractor):
    def __init__(self, observation_space, mode="depth", features_dim=256):
        if observation_space["state"].shape != (10,):
            raise ValueError("Goal-conditioned PPO requires the typed 10-feature observation")
        super().__init__(observation_space, mode, features_dim)
        self.final_state_encoder = deepcopy(self.state_encoder)
        self.final_output = deepcopy(self.output)
        self.phase_features_dim = features_dim
        self._features_dim = 2 * features_dim + 1

    def fuse_phases(self, sensors, state):
        lidar_size = self.lidar_encoder[-2].out_features
        lidar = sensors[:, :lidar_size]
        depth = sensors[:, lidar_size:]
        state = state.float()
        route = self.output(torch.cat((lidar, self.state_encoder(state), depth), dim=1))
        final = self.final_output(torch.cat((lidar, self.final_state_encoder(state), depth), dim=1))
        return torch.cat((route, final, state[:, -1:]), dim=1)

    def forward(self, observations):
        return self.fuse_phases(cache_sensor_features(self, observations), observations["state"])


class GoalPhaseHead(nn.Module):
    def __init__(self, features_dim, net_arch, activation, action_dim):
        super().__init__()
        self.features_dim = features_dim
        self.latent_dim_pi = action_dim
        self.latent_dim_vf = 1
        self.route = MlpExtractor(features_dim, net_arch, activation)
        self.final = MlpExtractor(features_dim, net_arch, activation)
        self.route_action = nn.Linear(self.route.latent_dim_pi, action_dim)
        self.final_action = nn.Linear(self.final.latent_dim_pi, action_dim)
        self.route_value = nn.Linear(self.route.latent_dim_vf, 1)
        self.final_value = nn.Linear(self.final.latent_dim_vf, 1)

    def _split(self, features):
        route, final, goal_is_final = features.split((self.features_dim, self.features_dim, 1), dim=1)
        return route, final, goal_is_final.bool()

    def forward_actor(self, features):
        route, final, is_final = self._split(features)
        return torch.where(
            is_final,
            self.final_action(self.final.forward_actor(final)),
            self.route_action(self.route.forward_actor(route)),
        )

    def forward_critic(self, features):
        route, final, is_final = self._split(features)
        return torch.where(
            is_final,
            self.final_value(self.final.forward_critic(final)),
            self.route_value(self.route.forward_critic(route)),
        )

    def forward(self, features):
        return self.forward_actor(features), self.forward_critic(features)


class GoalPhasePolicy(MultiInputActorCriticPolicy):
    def _build_mlp_extractor(self):
        self.mlp_extractor = GoalPhaseHead(
            self.features_extractor.phase_features_dim,
            self.net_arch, self.activation_fn, self.action_space.shape[0],
        )

    def _build(self, lr_schedule):
        super()._build(lr_schedule)
        self.action_net = nn.Identity()
        self.value_net = nn.Identity()
        self.optimizer = self.optimizer_class(
            self.parameters(), lr=lr_schedule(1), **self.optimizer_kwargs,
        )


def combine_goal_phases(route, final):
    """Initialize each phase from its source and require identical sensing."""
    guided, stop = route.policy, final.policy
    if route.observation_space != final.observation_space or route.action_space != final.action_space:
        raise ValueError("Source models have different observation or action contracts")
    continuous = getattr(route, "continuous_final_bearing", False)
    if continuous != getattr(final, "continuous_final_bearing", False):
        raise ValueError("Source models have different final bearing encodings")
    if guided.net_arch != stop.net_arch or guided.activation_fn is not stop.activation_fn:
        raise ValueError("Source networks use different head architectures")
    encoders = (guided.features_extractor, stop.features_extractor)
    if (not all(type(encoder) is FusionFeatureExtractor for encoder in encoders)
            or not guided.share_features_extractor or not stop.share_features_extractor
            or guided.use_sde or stop.use_sde):
        raise ValueError("Source models must use the shared fusion extractor and diagonal Gaussian actions")
    if not same_sensor_weights(*encoders):
        raise ValueError("Source models have different sensor weights")

    candidate = copy(route)
    candidate.policy_class = GoalPhasePolicy
    candidate.policy_kwargs = dict(route.policy_kwargs, features_extractor_class=GoalPhaseFeatures)
    candidate.policy = GoalPhasePolicy(
        route.observation_space, route.action_space, route.lr_schedule, **candidate.policy_kwargs,
    ).to(route.device)
    candidate.continuous_final_bearing = continuous
    features = candidate.policy.features_extractor
    source, goal = encoders
    copied = ((features.state_encoder, source.state_encoder), (features.output, source.output),
              (features.final_state_encoder, goal.state_encoder), (features.final_output, goal.output),
              (features.lidar_encoder, source.lidar_encoder))
    for target, original in copied:
        target.load_state_dict(original.state_dict())
    if features.mode == "depth":
        features.depth_temporal.load_state_dict(source.depth_temporal.state_dict())

    head = candidate.policy.mlp_extractor
    for name, policy in (("route", guided), ("final", stop)):
        getattr(head, name).load_state_dict(policy.mlp_extractor.state_dict())
        getattr(head, name + "_action").load_state_dict(policy.action_net.state_dict())
        getattr(head, name + "_value").load_state_dict(policy.value_net.state_dict())
    with torch.no_grad():
        candidate.policy.log_std.copy_(stop.log_std)
    return candidate
