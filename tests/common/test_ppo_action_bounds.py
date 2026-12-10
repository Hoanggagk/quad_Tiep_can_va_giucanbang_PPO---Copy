from __future__ import annotations

import unittest
from unittest.mock import patch

import numpy as np

try:
    import torch

    from drone_control.algorithms.ppo import (
        MEAN_TANH_GAUSSIAN,
        ActorCritic,
        PPO,
        ScaleAction,
        device,
    )

    TORCH_AVAILABLE = True
except ModuleNotFoundError:
    torch = None
    TORCH_AVAILABLE = False


@unittest.skipUnless(TORCH_AVAILABLE, "PyTorch chưa được cài trong interpreter này")
class TestScaleAction(unittest.TestCase):
    def test_symmetric_scalar_bounds(self) -> None:
        layer = ScaleAction(-1.5, 1.5, action_dim=3)
        values = torch.tensor([[-1.0, 0.0, 1.0]])
        output = layer(values)
        torch.testing.assert_close(output, torch.tensor([[-1.5, 0.0, 1.5]]))

    def test_asymmetric_vector_bounds(self) -> None:
        layer = ScaleAction([-2.0, 0.0], [2.0, 10.0], action_dim=2)
        values = torch.tensor([[0.0, 0.0]])
        output = layer(values)
        torch.testing.assert_close(output, torch.tensor([[0.0, 5.0]]))

    def test_invalid_bounds_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            ScaleAction([0.0, 0.0], [1.0], action_dim=3)
        with self.assertRaises(ValueError):
            ScaleAction(1.0, -1.0, action_dim=1)


@unittest.skipUnless(TORCH_AVAILABLE, "PyTorch chưa được cài trong interpreter này")
class TestActorCriticActionBounds(unittest.TestCase):
    def test_tanh_motor_policy_starts_at_hover_action(self):
        model = ActorCritic(
            state_dim=13,
            action_dim=4,
            action_std_init=0.1,
            action_low=-1.0,
            action_high=1.0,
            action_distribution=MEAN_TANH_GAUSSIAN,
        )
        state = torch.randn(13, device=next(model.parameters()).device)
        self.assertIsInstance(model.state_norm, torch.nn.Identity)
        self.assertIsInstance(model.actor[-1], torch.nn.Tanh)
        action = model.act_deterministic(state)
        torch.testing.assert_close(action, torch.zeros_like(action))

    def test_velocity_forward_shape_and_default_bounds(self) -> None:
        model = ActorCritic(13, 3, action_std_init=0.01)
        states = torch.zeros((5, 13))
        means = model.actor(model.state_norm(states))
        self.assertEqual(tuple(means.shape), (5, 3))
        self.assertTrue(torch.all(means >= -1.5))
        self.assertTrue(torch.all(means <= 1.5))
        self.assertEqual(model.action_low, (-1.5, -1.5, -1.5))
        self.assertEqual(model.action_high, (1.5, 1.5, 1.5))

    def test_motor_forward_shape_and_normalized_bounds(self) -> None:
        model = ActorCritic(
            17,
            4,
            action_std_init=0.01,
            action_low=-1.0,
            action_high=1.0,
        )
        states = torch.zeros((5, 17))
        means = model.actor(model.state_norm(states))
        self.assertEqual(tuple(means.shape), (5, 4))
        self.assertTrue(torch.all(means >= -1.0))
        self.assertTrue(torch.all(means <= 1.0))

    def test_sampled_action_is_clipped_to_configured_bounds(self) -> None:
        model = ActorCritic(
            17,
            4,
            action_std_init=100.0,
            action_low=-1.0,
            action_high=1.0,
        ).to(device)
        for _ in range(10):
            action, _, _ = model.act(torch.zeros(17, device=device))
            self.assertTrue(torch.all(action >= -1.0))
            self.assertTrue(torch.all(action <= 1.0))

    def test_mean_tanh_uses_raw_samples_for_gaussian_log_probability(self) -> None:
        agent = PPO(13, 4, 3e-4, 3e-4, 0.995, 1, 0.2, 0.6,
                    action_low=-1.0, action_high=1.0,
                    action_distribution=MEAN_TANH_GAUSSIAN, action_correlation=0.20)
        state = torch.zeros(13, device=device)
        raw = torch.tensor([-1.4, 0.2, 1.7, 0.0], device=device)
        mean = agent.policy_old.act_deterministic(state)
        gaussian = torch.distributions.MultivariateNormal(
            mean, agent.policy_old._covariance_matrix(mean)
        )
        with patch.object(torch.distributions.MultivariateNormal, "sample", return_value=raw):
            action = agent.select_action(state.cpu().numpy())
        np.testing.assert_array_equal(action, raw.cpu().numpy())
        torch.testing.assert_close(agent.buffer.actions[0], raw)
        torch.testing.assert_close(agent.buffer.logprobs[0], gaussian.log_prob(raw))

        logprob, _, entropy = agent.policy.evaluate(state[None], raw[None])
        torch.testing.assert_close(logprob[0], gaussian.log_prob(raw))
        torch.testing.assert_close(entropy[0], gaussian.entropy())

    def test_correlated_motor_covariance_keeps_rollout_batch_shape(self) -> None:
        model = ActorCritic(
            13,
            4,
            action_std_init=0.1,
            action_low=-1.0,
            action_high=1.0,
            action_distribution=MEAN_TANH_GAUSSIAN,
            action_correlation=0.5,
        ).to(device)
        covariance = model._covariance_matrix(torch.zeros(4, device=device))
        torch.testing.assert_close(
            covariance,
            torch.full((4, 4), 0.005, device=device).fill_diagonal_(0.01),
        )

        states = torch.zeros((5, 13), device=device)
        actions = torch.stack([model.act(state)[0] for state in states])
        logprobs, _, entropy = model.evaluate(states, actions)
        self.assertEqual(tuple(actions.shape), (5, 4))
        self.assertEqual(tuple(logprobs.shape), (5,))
        self.assertEqual(tuple(entropy.shape), (5,))

    def test_invalid_action_correlation_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            ActorCritic(13, 4, 0.1, action_correlation=1.0)

    def test_bounds_do_not_add_state_dict_keys(self) -> None:
        velocity_model = ActorCritic(13, 3, action_std_init=0.6)
        clone = ActorCritic(13, 3, action_std_init=0.6)
        clone.load_state_dict(velocity_model.state_dict())
        self.assertFalse(
            any("action_low" in key or "action_high" in key for key in velocity_model.state_dict())
        )


@unittest.skipUnless(TORCH_AVAILABLE, "PyTorch chưa được cài trong interpreter này")
class TestPPOConfigurations(unittest.TestCase):
    @staticmethod
    def make_ppo(state_dim: int, action_dim: int, **kwargs) -> PPO:
        return PPO(
            state_dim,
            action_dim,
            lr_actor=3e-4,
            lr_critic=1e-3,
            gamma=0.99,
            K_epochs=2,
            eps_clip=0.2,
            action_std_init=0.01,
            **kwargs,
        )

    def test_existing_velocity_constructor_keeps_old_default(self) -> None:
        agent = self.make_ppo(13, 3)
        self.assertEqual(agent.action_low, (-1.5, -1.5, -1.5))
        self.assertEqual(agent.action_high, (1.5, 1.5, 1.5))
        action = agent.select_action(np.zeros(13, dtype=np.float32))
        self.assertEqual(action.shape, (3,))
        self.assertTrue(np.all(action >= -1.5))
        self.assertTrue(np.all(action <= 1.5))

    def test_motor_constructor_uses_normalized_bounds(self) -> None:
        agent = self.make_ppo(
            17,
            4,
            action_low=-1.0,
            action_high=1.0,
            action_distribution=MEAN_TANH_GAUSSIAN,
        )
        action = agent.select_action(np.zeros(17, dtype=np.float32))
        self.assertEqual(action.shape, (4,))
        self.assertEqual(agent.action_low, (-1.0,) * 4)
        self.assertEqual(agent.action_high, (1.0,) * 4)
        self.assertEqual(agent.action_distribution, MEAN_TANH_GAUSSIAN)

    def test_motor_constructor_uses_collective_correlation(self) -> None:
        agent = self.make_ppo(13, 4, action_correlation=0.5)
        self.assertEqual(agent.action_correlation, 0.5)
        self.assertEqual(agent.policy.action_correlation, 0.5)

    def test_vector_bounds_are_supported(self) -> None:
        agent = self.make_ppo(
            4,
            2,
            action_low=[-2.0, 0.0],
            action_high=[2.0, 1.0],
        )
        action = agent.select_action(np.zeros(4, dtype=np.float32))
        self.assertGreaterEqual(action[0], -2.0)
        self.assertLessEqual(action[0], 2.0)
        self.assertGreaterEqual(action[1], 0.0)
        self.assertLessEqual(action[1], 1.0)

    def test_mean_tanh_policy_can_complete_an_update(self) -> None:
        agent = self.make_ppo(
            17,
            4,
            action_low=-1.0,
            action_high=1.0,
            action_distribution=MEAN_TANH_GAUSSIAN,
        )
        for index in range(4):
            state = np.full(17, index * 0.01, dtype=np.float32)
            next_state = np.full(17, (index + 1) * 0.01, dtype=np.float32)
            agent.select_action(state)
            agent.record_outcome(
                float(index + 1),
                terminated=index == 3,
                truncated=False,
                next_state=next_state,
            )
        losses = agent.update()
        self.assertEqual(len(losses), 3)
        self.assertTrue(all(np.isfinite(value) for value in losses))
        self.assertEqual(agent.buffer.actions, [])

    def test_load_reads_checkpoint_once_for_both_policies(self) -> None:
        agent = self.make_ppo(13, 3)
        state_dict = agent.policy.state_dict()
        with patch(
            "drone_control.algorithms.ppo.torch.load", return_value=state_dict
        ) as load_checkpoint:
            agent.load("checkpoint.pth")
        load_checkpoint.assert_called_once()
        for key, value in state_dict.items():
            torch.testing.assert_close(agent.policy_old.state_dict()[key], value)
            torch.testing.assert_close(agent.policy.state_dict()[key], value)


if __name__ == "__main__":
    unittest.main()
