"""Tests for rlhf.py — KL divergence, PPO, RLHF objective."""

from __future__ import annotations

import numpy as np
import pytest

from src.semester_1.module_01_transformers.week_2_pretraining.rlhf import (
    demonstrate_kl_penalty_effect,
    kl_divergence_categorical,
    kl_divergence_from_logprobs,
    ppo_clipped_objective,
    rlhf_reward,
    simulate_rlhf_step,
)

# ── KL divergence ─────────────────────────────────────────────────────────


class TestKLDivergence:
    """KL divergence estimators."""

    def test_same_policy_zero_kl(self) -> None:
        lp = np.array([-1.0, -2.0, -3.0])
        kl = kl_divergence_from_logprobs(lp, lp)
        np.testing.assert_allclose(kl, 0.0)

    def test_positive_when_policy_higher(self) -> None:
        pol = np.array([-0.5, -1.0])
        ref = np.array([-1.0, -2.0])
        kl = kl_divergence_from_logprobs(pol, ref)
        assert np.all(kl > 0)

    def test_categorical_same_dist(self) -> None:
        logits = np.array([1.0, 2.0, 3.0])
        assert kl_divergence_categorical(logits, logits) == pytest.approx(0.0, abs=1e-10)

    def test_categorical_non_negative(self) -> None:
        rng = np.random.default_rng(0)
        p = rng.normal(0, 2, (10,))
        q = rng.normal(0, 2, (10,))
        assert kl_divergence_categorical(p, q) >= -1e-10

    def test_categorical_not_symmetric(self) -> None:
        p = np.array([2.0, 0.0])
        q = np.array([0.0, 2.0])
        kl_pq = kl_divergence_categorical(p, q)
        kl_qp = kl_divergence_categorical(q, p)
        # KL is in general not symmetric
        assert kl_pq > 0 and kl_qp > 0


# ── PPO ───────────────────────────────────────────────────────────────────


class TestPPO:
    """PPO clipped surrogate objective."""

    def test_no_change_zero_objective(self) -> None:
        """Zero log-ratio (ratio=1) and zero advantage → objective=0."""
        adv = np.zeros(10)
        lr = np.zeros(10)
        assert ppo_clipped_objective(adv, lr) == pytest.approx(0.0)

    def test_positive_advantage_positive_objective(self) -> None:
        """With positive advantages and small positive ratio, objective > 0."""
        adv = np.ones(10)
        lr = np.full(10, 0.1)  # ratio ≈ 1.1
        assert ppo_clipped_objective(adv, lr) > 0

    def test_clipping_limits_objective(self) -> None:
        """Very large ratios should be clipped."""
        adv = np.ones(10)
        lr_small = np.full(10, 0.1)
        lr_huge = np.full(10, 10.0)  # ratio ≈ 22000x
        ppo_clipped_objective(adv, lr_small)
        obj_huge = ppo_clipped_objective(adv, lr_huge, epsilon=0.2)
        # Huge ratio gets clipped to 1.2, so objective should be similar
        assert obj_huge == pytest.approx(1.2, rel=0.1)

    def test_negative_advantage_clips_correctly(self) -> None:
        """Negative advantage with very low ratio → clips at 1-ε."""
        adv = -np.ones(5)
        lr = np.full(5, -5.0)  # ratio ≈ 0.0067
        obj = ppo_clipped_objective(adv, lr, epsilon=0.2)
        # min(tiny * -1, 0.8 * -1) = min(-0.0067, -0.8) = -0.8
        assert obj == pytest.approx(-0.8, rel=0.1)


# ── RLHF reward ──────────────────────────────────────────────────────────


class TestRLHFReward:
    """RLHF objective = reward - beta * KL."""

    def test_zero_kl(self) -> None:
        rewards = np.array([1.0, 2.0])
        kl = np.zeros((2, 5))
        modified = rlhf_reward(rewards, kl, beta=0.1)
        np.testing.assert_allclose(modified, rewards)

    def test_kl_reduces_reward(self) -> None:
        rewards = np.array([1.0])
        kl = np.ones((1, 10))
        modified = rlhf_reward(rewards, kl, beta=0.1)
        assert modified[0] < rewards[0]

    def test_higher_beta_more_penalty(self) -> None:
        rewards = np.array([1.0])
        kl = np.ones((1, 10))
        low = rlhf_reward(rewards, kl, beta=0.1)
        high = rlhf_reward(rewards, kl, beta=1.0)
        assert high[0] < low[0]


# ── Simulate RLHF step ───────────────────────────────────────────────────


class TestSimulateRLHFStep:
    """Full RLHF step simulation."""

    def test_returns_result(self) -> None:
        rng = np.random.default_rng(0)
        bs, sl = 8, 10
        pol = rng.normal(-2, 0.5, (bs, sl))
        ref = rng.normal(-2, 0.5, (bs, sl))
        old = pol.copy()
        rew = rng.normal(0, 1, (bs,))
        result = simulate_rlhf_step(pol, ref, rew, old)
        assert np.isfinite(result.mean_reward)
        assert np.isfinite(result.ppo_objective)

    def test_zero_kl_when_same(self) -> None:
        rng = np.random.default_rng(1)
        bs, sl = 4, 5
        lp = rng.normal(-2, 0.5, (bs, sl))
        rew = np.ones(bs)
        result = simulate_rlhf_step(lp, lp, rew, lp)
        assert result.mean_kl == pytest.approx(0.0, abs=1e-10)


# ── KL penalty demonstration ─────────────────────────────────────────────


class TestKLPenaltyEffect:
    """β sweep demonstration."""

    def test_returns_arrays(self) -> None:
        data = demonstrate_kl_penalty_effect()
        assert "beta_values" in data
        assert "mean_rlhf_reward" in data
        assert "mean_kl" in data

    def test_higher_beta_lower_reward(self) -> None:
        data = demonstrate_kl_penalty_effect()
        # At β=0, no penalty; reward should be higher than at β=2
        assert data["mean_rlhf_reward"][0] > data["mean_rlhf_reward"][-1]
