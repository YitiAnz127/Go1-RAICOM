import unittest

import numpy as np
from importlib.util import find_spec

if not find_spec("torch") or not find_spec("stable_baselines3"):
    raise unittest.SkipTest("Joint training tests require torch and stable-baselines3")

import torch
from gymnasium import spaces

from inspection_env import POLICY
from joint_policy import ACTION_LIMIT, OBS_SIZE, JointPolicy, actor_weights, initialize_actor, policy_kwargs
from joint_weight_select import interpolate_actor
from vendor.weeble.eval.sim import Policy


class JointPolicyTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.reference = Policy.load(POLICY)
        self.policy = JointPolicy(
            spaces.Box(-np.inf, np.inf, (OBS_SIZE,), dtype=np.float32),
            spaces.Box(-ACTION_LIMIT, ACTION_LIMIT, (12,), dtype=np.float32),
            lambda _: 1e-3,
            **policy_kwargs(),
        )
        initialize_actor(self.policy, self.reference)
        rng = np.random.default_rng(41)
        self.obs = rng.normal(0, 0.12, (7, OBS_SIZE)).astype(np.float32)
        self.obs[:, :48] = self.reference.mean + self.obs[:, :48] * self.reference.std
        self.obs[:, -12:] = self.reference.action(self.obs[:, :48])
        self.obs[:, -24:-12] = self.obs[:, -12:] + 0.14

    def test_imported_actor_initially_reproduces_all_twelve_guide_targets(self):
        result, _ = self.policy.predict(self.obs, deterministic=True)
        np.testing.assert_allclose(result, self.obs[:, -24:-12], atol=4e-6)

    def test_optimizer_updates_the_imported_joint_weight_matrix(self):
        before = self.policy.action_net.weight.detach().clone()
        obs = torch.as_tensor(self.obs)
        means, _, _ = self.policy(obs, deterministic=True)
        target = means.detach() + 0.045
        loss = (means - target).square().mean()
        self.policy.optimizer.zero_grad()
        loss.backward()
        self.policy.optimizer.step()
        self.assertGreater(float(torch.linalg.vector_norm(self.policy.action_net.weight.detach() - before)), 0.0)

    def test_rollout_and_training_use_the_same_gaussian(self):
        obs = torch.as_tensor(self.obs)
        acts, values, logp = self.policy(obs)
        eval_values, eval_logp, _ = self.policy.evaluate_actions(obs, acts)
        torch.testing.assert_close(values, eval_values)
        torch.testing.assert_close(logp, eval_logp)

    def test_weight_interpolation_changes_every_actor_tensor_at_the_expected_fraction(self):
        original = actor_weights(self.policy)
        tuned = {name: tensor + 0.125 for name, tensor in original.items()}
        interpolate_actor(self.policy, original, tuned, 0.55)
        for name, value in actor_weights(self.policy).items():
            torch.testing.assert_close(value, original[name] + 0.06875)


if __name__ == "__main__":
    unittest.main()
