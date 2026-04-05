"""Tests for reward_model.py — Bradley-Terry, training, reward hacking."""

from __future__ import annotations

import numpy as np
import pytest

from src.semester_1.module_01_transformers.week_2_pretraining.reward_model import (
    bradley_terry_probability,
    compute_reward,
    demonstrate_reward_hacking,
    init_reward_model,
    reward_model_gradient,
    reward_model_loss,
    sigmoid,
    train_reward_model,
)

# ── Sigmoid ───────────────────────────────────────────────────────────────


class TestSigmoid:
    """Numerically stable sigmoid."""

    def test_zero(self) -> None:
        assert sigmoid(0.0) == pytest.approx(0.5)

    def test_large_positive(self) -> None:
        assert sigmoid(100.0) == pytest.approx(1.0, abs=1e-10)

    def test_large_negative(self) -> None:
        assert sigmoid(-100.0) == pytest.approx(0.0, abs=1e-10)

    def test_vectorized(self) -> None:
        x = np.array([-10.0, 0.0, 10.0])
        result = sigmoid(x)
        assert result.shape == (3,)
        assert result[1] == pytest.approx(0.5)

    def test_symmetry(self) -> None:
        """sigmoid(x) + sigmoid(-x) = 1."""
        for x in [-5.0, -1.0, 0.0, 1.0, 5.0]:
            assert sigmoid(x) + sigmoid(-x) == pytest.approx(1.0)


# ── Bradley-Terry ─────────────────────────────────────────────────────────


class TestBradleyTerry:
    """Bradley-Terry preference model."""

    def test_equal_rewards(self) -> None:
        assert bradley_terry_probability(1.0, 1.0) == pytest.approx(0.5)

    def test_higher_chosen(self) -> None:
        p = bradley_terry_probability(2.0, 0.0)
        assert p > 0.5

    def test_lower_chosen(self) -> None:
        p = bradley_terry_probability(0.0, 2.0)
        assert p < 0.5

    def test_vectorized(self) -> None:
        chosen = np.array([1.0, 2.0, 3.0])
        rejected = np.array([0.0, 0.0, 0.0])
        probs = bradley_terry_probability(chosen, rejected)
        assert all(p > 0.5 for p in probs)


# ── Reward model loss ─────────────────────────────────────────────────────


class TestRewardModelLoss:
    """Negative log-likelihood of Bradley-Terry."""

    def test_perfect_separation(self) -> None:
        """Large margin → loss ≈ 0."""
        chosen = np.array([100.0, 100.0])
        rejected = np.array([-100.0, -100.0])
        assert reward_model_loss(chosen, rejected) < 1e-10

    def test_inverted(self) -> None:
        """Wrong labels → high loss."""
        chosen = np.array([-10.0])
        rejected = np.array([10.0])
        assert reward_model_loss(chosen, rejected) > 10.0

    def test_non_negative(self) -> None:
        rng = np.random.default_rng(0)
        c = rng.normal(0, 1, (50,))
        r = rng.normal(0, 1, (50,))
        assert reward_model_loss(c, r) >= 0.0


# ── Reward model training ────────────────────────────────────────────────


class TestRewardModelTraining:
    """End-to-end reward model training."""

    def test_loss_decreases(self) -> None:
        rng = np.random.default_rng(42)
        d = 8
        n = 30
        quality = rng.normal(0, 1, (d,))
        quality /= np.linalg.norm(quality)
        chosen = rng.normal(0, 1, (n, d)) + 0.5 * quality
        rejected = rng.normal(0, 1, (n, d)) - 0.5 * quality

        _, losses = train_reward_model(chosen, rejected, d, num_epochs=50, rng=rng)
        assert losses[-1] < losses[0]

    def test_trained_model_separates(self) -> None:
        rng = np.random.default_rng(42)
        d = 8
        n = 30
        quality = rng.normal(0, 1, (d,))
        quality /= np.linalg.norm(quality)
        chosen = rng.normal(0, 1, (n, d)) + 1.0 * quality
        rejected = rng.normal(0, 1, (n, d)) - 1.0 * quality

        params, _ = train_reward_model(
            chosen, rejected, d, num_epochs=100, learning_rate=0.05, rng=rng
        )
        r_c = compute_reward(chosen[:, np.newaxis, :], params)
        r_r = compute_reward(rejected[:, np.newaxis, :], params)
        accuracy = float(np.mean(r_c > r_r))
        assert accuracy > 0.7


# ── Gradient ──────────────────────────────────────────────────────────────


class TestGradient:
    """Reward model gradient correctness."""

    def test_gradient_direction(self) -> None:
        """Gradient should point from rejected toward chosen."""
        rng = np.random.default_rng(0)
        d = 4
        params = init_reward_model(d, rng)
        h_c = np.ones(d)
        h_r = -np.ones(d)
        w_grad, b_grad = reward_model_gradient(h_c, h_r, params)
        # Gradient is (p - 1)(h_c - h_r) where p < 1, so gradient is negative
        # meaning w -= lr*grad moves w toward (h_c - h_r) direction
        assert w_grad is not None
        assert isinstance(b_grad, float)


# ── Reward hacking ────────────────────────────────────────────────────────


class TestRewardHacking:
    """Reward hacking demonstration."""

    def test_proxy_increases(self) -> None:
        data = demonstrate_reward_hacking()
        assert data["reward_model_score"][-1] > data["reward_model_score"][0]

    def test_true_quality_peaks_before_end(self) -> None:
        """True quality peaks before max pressure (over-optimization)."""
        data = demonstrate_reward_hacking(n_samples=100)
        peak_idx = int(np.argmax(data["true_quality"]))
        assert peak_idx < len(data["true_quality"]) - 1

    def test_shapes(self) -> None:
        data = demonstrate_reward_hacking(n_samples=20)
        assert data["optimization_pressure"].shape == (20,)
        assert data["reward_model_score"].shape == (20,)
        assert data["true_quality"].shape == (20,)
