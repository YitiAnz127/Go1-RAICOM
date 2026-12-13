"""Trainable Go1 joint actor initialized from the released locomotion MLP."""

import numpy as np
import torch
from stable_baselines3.common.policies import ActorCriticPolicy

BASE_OBS = 48
JOINTS = 12
OBS_SIZE = 96
ACTION_LIMIT = 2.0
ACTOR_WIDTHS = (512, 256, 128)
RESIDUAL_LIMIT = 0.48


def policy_kwargs():
    return {
        "net_arch": {"pi": list(ACTOR_WIDTHS), "vf": [256, 128]},
        "activation_fn": torch.nn.SiLU,
        "log_std_init": -2.65,
    }


class JointPolicy(ActorCriticPolicy):
    """The Gaussian commands actual normalized PD targets for all 12 joints."""

    def _joint_distribution(self, latent, observation):
        anchor = observation[:, -2 * JOINTS:-JOINTS]
        frozen = observation[:, -JOINTS:]
        improved = torch.tanh(self.action_net(latent))
        correction = (improved - frozen).clamp(-RESIDUAL_LIMIT, RESIDUAL_LIMIT)
        mean = (anchor + correction).clamp(-ACTION_LIMIT, ACTION_LIMIT)
        return self.action_dist.proba_distribution(mean, self.log_std)

    def forward(self, obs, deterministic=False):
        latent_pi, latent_vf = self.mlp_extractor(self.extract_features(obs))
        distribution = self._joint_distribution(latent_pi, obs)
        actions = distribution.get_actions(deterministic=deterministic)
        return actions, self.value_net(latent_vf), distribution.log_prob(actions)

    def get_distribution(self, obs):
        latent = self.mlp_extractor.forward_actor(self.extract_features(obs))
        return self._joint_distribution(latent, obs)

    def evaluate_actions(self, obs, actions):
        latent_pi, latent_vf = self.mlp_extractor(self.extract_features(obs))
        distribution = self._joint_distribution(latent_pi, obs)
        return self.value_net(latent_vf), distribution.log_prob(actions), distribution.entropy()


def initialize_actor(policy, reference):
    """Import the original weights and fold its affine input normalization into layer one."""
    if not reference.spec["normalizer"]["enabled"] or reference.spec["normalizer"]["clip"] is not None:
        raise ValueError("Expected the released affine, unclipped Go1 normalizer")
    if reference.mean.size != BASE_OBS or np.any(reference.std <= 0) or reference.action_size != JOINTS:
        raise ValueError("Expected the 48-state, 12-joint Go1 policy")
    actor = policy.mlp_extractor.policy_net
    with torch.no_grad():
        first, first_bias = reference.layers[0]
        weight = first.T / reference.std[None, :]
        bias = first_bias - weight @ reference.mean
        actor[0].weight.zero_()
        actor[0].weight[:, :BASE_OBS].copy_(torch.from_numpy(weight))
        actor[0].bias.copy_(torch.from_numpy(bias))
        for i in range(1, len(ACTOR_WIDTHS)):
            matrix, offset = reference.layers[i]
            actor[2 * i].weight.copy_(torch.from_numpy(matrix.T.copy()))
            actor[2 * i].bias.copy_(torch.from_numpy(offset.copy()))
        matrix, offset = reference.layers[-1]
        policy.action_net.weight.copy_(torch.from_numpy(matrix[:, :JOINTS].T.copy()))
        policy.action_net.bias.copy_(torch.from_numpy(offset[:JOINTS].copy()))


def actor_weights(policy):
    return {
        name: value.detach().cpu().clone()
        for name, value in policy.named_parameters()
        if name.startswith(("mlp_extractor.policy_net.", "action_net."))
    }


def weight_delta(policy, initial):
    current = actor_weights(policy)
    return {
        name: {
            "rms": float((value - initial[name]).square().mean().sqrt()),
            "max_abs": float((value - initial[name]).abs().max()),
        }
        for name, value in current.items()
    }
