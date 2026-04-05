"""Tests for dpo.py — DPO loss, implicit reward, gradient, simulation."""

from __future__ import annotations

import numpy as np
import pytest

from src.semester_1.module_01_transformers.week_2_pretraining.dpo import (
    compare_dpo_rlhf_equivalence,
    dpo_gradient_coefficient,
    dpo_implicit_reward,
    dpo_loss,
    evaluate_dpo,
    simulate_dpo_training,
)

# ── DPO loss ──────────────────────────────────────────────────────────────


class TestDPOLoss:
    """DPO training loss."""

    def test_perfect_preference(self) -> None:
        """Large positive δ → loss ≈ 0."""
        chosen = np.array([10.0])
        rejected = np.array([-10.0])
        ref_c = np.zeros(1)
        ref_r = np.zeros(1)
        loss = dpo_loss(chosen, rejected, ref_c, ref_r, beta=1.0)
        assert loss < 1e-4

    def test_inverted_preference(self) -> None:
        """Wrong ranking → high loss."""
        chosen = np.array([-10.0])
        rejected = np.array([10.0])
        ref_c = np.zeros(1)
        ref_r = np.zeros(1)
        loss = dpo_loss(chosen, rejected, ref_c, ref_r, beta=1.0)
        assert loss > 10.0

    def test_equal_gives_log2(self) -> None:
        """δ = 0 → loss = log(2)."""
        z = np.array([0.0])
        loss = dpo_loss(z, z, z, z, beta=0.1)
        assert loss == pytest.approx(np.log(2), rel=1e-6)

    def test_non_negative(self) -> None:
        rng = np.random.default_rng(0)
        n = 50
        loss = dpo_loss(
            rng.normal(0, 1, n),
            rng.normal(0, 1, n),
            rng.normal(0, 1, n),
            rng.normal(0, 1, n),
        )
        assert loss >= 0.0

    def test_higher_beta_sharper(self) -> None:
        """Higher β → loss more sensitive to margin."""
        chosen = np.array([1.0])
        rejected = np.array([0.0])
        ref = np.zeros(1)
        loss_low = dpo_loss(chosen, rejected, ref, ref, beta=0.01)
        loss_high = dpo_loss(chosen, rejected, ref, ref, beta=1.0)
        # Higher β, same positive margin → smaller loss
        assert loss_high < loss_low


# ── Implicit reward ───────────────────────────────────────────────────────


class TestImplicitReward:
    """DPO implicit reward = β · log(π/π_ref)."""

    def test_zero_when_same(self) -> None:
        lp = np.array([1.0, 2.0])
        r = dpo_implicit_reward(lp, lp, beta=0.1)
        np.testing.assert_allclose(r, 0.0)

    def test_positive_when_policy_higher(self) -> None:
        pol = np.array([0.0])
        ref = np.array([-1.0])
        r = dpo_implicit_reward(pol, ref, beta=0.5)
        assert r[0] > 0

    def test_scales_with_beta(self) -> None:
        pol = np.array([1.0])
        ref = np.array([0.0])
        r1 = dpo_implicit_reward(pol, ref, beta=0.1)
        r2 = dpo_implicit_reward(pol, ref, beta=1.0)
        assert r2[0] == pytest.approx(10.0 * r1[0])


# ── Gradient coefficient ─────────────────────────────────────────────────


class TestGradientCoefficient:
    """sigma(-beta*delta): high when model gets preference wrong."""

    def test_range_zero_one(self) -> None:
        rng = np.random.default_rng(0)
        n = 100
        gw = dpo_gradient_coefficient(
            rng.normal(0, 1, n),
            rng.normal(0, 1, n),
            rng.normal(0, 1, n),
            rng.normal(0, 1, n),
        )
        assert np.all(gw > 0) and np.all(gw < 1)

    def test_high_when_wrong(self) -> None:
        """If policy prefers rejected, gradient weight should be high."""
        # Policy thinks rejected is much better
        pol_c = np.array([-5.0])
        pol_r = np.array([5.0])
        ref = np.zeros(1)
        gw = dpo_gradient_coefficient(pol_c, pol_r, ref, ref, beta=1.0)
        assert gw[0] > 0.9

    def test_low_when_correct(self) -> None:
        """If policy strongly prefers chosen, gradient weight → 0."""
        pol_c = np.array([10.0])
        pol_r = np.array([-10.0])
        ref = np.zeros(1)
        gw = dpo_gradient_coefficient(pol_c, pol_r, ref, ref, beta=1.0)
        assert gw[0] < 0.01


# ── Evaluate DPO ──────────────────────────────────────────────────────────


class TestEvaluateDPO:
    """DPO evaluation diagnostics."""

    def test_returns_all_fields(self) -> None:
        rng = np.random.default_rng(0)
        n = 20
        result = evaluate_dpo(
            rng.normal(0, 1, n),
            rng.normal(0, 1, n),
            rng.normal(0, 1, n),
            rng.normal(0, 1, n),
        )
        assert np.isfinite(result.loss)
        assert 0.0 <= result.accuracy <= 1.0
        assert 0.0 < result.mean_gradient_weight < 1.0


# ── Simulation ────────────────────────────────────────────────────────────


class TestSimulateDPOTraining:
    """DPO training simulation."""

    def test_loss_decreases(self) -> None:
        h = simulate_dpo_training(n_pairs=100, num_steps=30)
        assert h["loss"][-1] < h["loss"][0]

    def test_accuracy_increases(self) -> None:
        h = simulate_dpo_training(n_pairs=100, num_steps=30)
        assert h["accuracy"][-1] > h["accuracy"][0]


# ── DPO-RLHF equivalence ─────────────────────────────────────────────────


class TestDPORLHFEquivalence:
    """Implicit DPO reward reproduces true ranking."""

    def test_high_agreement(self) -> None:
        result = compare_dpo_rlhf_equivalence(n_samples=5000)
        assert result["ranking_agreement"] > 0.99
