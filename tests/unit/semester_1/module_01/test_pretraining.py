"""Tests for pretraining.py — cross-entropy, perplexity, LR schedule, compute."""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from src.semester_1.module_01_transformers.week_2_pretraining.pretraining import (
    ChinchillaEstimate,
    LRScheduleConfig,
    chinchilla_optimal,
    compare_known_models,
    cross_entropy_loss,
    estimate_gpu_hours,
    estimate_training_flops,
    log_probs_from_logits,
    perplexity,
    warmup_cosine_schedule,
)

# ── Cross-entropy ─────────────────────────────────────────────────────────


class TestCrossEntropyLoss:
    """Cross-entropy loss tests."""

    def test_perfect_prediction(self) -> None:
        """Perfect logits → loss near 0."""
        logits = np.array([[100.0, -100.0, -100.0], [-100.0, 100.0, -100.0]])
        targets = np.array([0, 1])
        loss = cross_entropy_loss(logits, targets)
        assert loss < 1e-10

    def test_uniform_prediction(self) -> None:
        """Uniform logits → loss = log(vocab_size)."""
        vocab = 10
        logits = np.zeros((5, vocab))
        targets = np.zeros(5, dtype=np.int64)
        loss = cross_entropy_loss(logits, targets)
        assert abs(loss - np.log(vocab)) < 1e-6

    def test_batch_dimension(self) -> None:
        """Batch and non-batch give the same result."""
        rng = np.random.default_rng(0)
        logits_2d = rng.normal(0, 1, (4, 8))
        targets_1d = rng.integers(0, 8, size=(4,))
        loss_2d = cross_entropy_loss(logits_2d, targets_1d)
        loss_3d = cross_entropy_loss(logits_2d[np.newaxis], targets_1d[np.newaxis])
        assert abs(loss_2d - loss_3d) < 1e-12

    def test_loss_positive(self) -> None:
        """CE loss is always non-negative."""
        rng = np.random.default_rng(1)
        logits = rng.normal(0, 2, (3, 6, 10))
        targets = rng.integers(0, 10, size=(3, 6))
        assert cross_entropy_loss(logits, targets) >= 0.0

    def test_numerical_stability_large_logits(self) -> None:
        """Very large logits should not produce NaN or Inf."""
        logits = np.array([[1e6, 0.0, -1e6]])
        targets = np.array([0])
        loss = cross_entropy_loss(logits, targets)
        assert np.isfinite(loss)


# ── Perplexity ────────────────────────────────────────────────────────────


class TestPerplexity:
    """Perplexity = exp(loss)."""

    def test_zero_loss(self) -> None:
        assert perplexity(0.0) == pytest.approx(1.0)

    def test_log_vocab_loss(self) -> None:
        """Loss = log(V) → PPL = V."""
        assert perplexity(np.log(100)) == pytest.approx(100.0, rel=1e-6)

    def test_monotonic(self) -> None:
        assert perplexity(1.0) < perplexity(2.0)


# ── Log-probs ─────────────────────────────────────────────────────────────


class TestLogProbsFromLogits:
    """Per-token log-probs extraction."""

    def test_sums_to_one(self) -> None:
        """Exp of all log-probs should sum to 1."""
        rng = np.random.default_rng(2)
        logits = rng.normal(0, 1, (5, 8))
        all_lp = []
        for v in range(8):
            lp = log_probs_from_logits(logits, np.full(5, v, dtype=np.int64))
            all_lp.append(lp)
        total = np.sum(np.exp(np.stack(all_lp, axis=-1)), axis=-1)
        np.testing.assert_allclose(total, 1.0, atol=1e-6)

    def test_shape_2d(self) -> None:
        logits = np.zeros((3, 4))
        targets = np.array([0, 1, 2])
        result = log_probs_from_logits(logits, targets)
        assert result.shape == (3,)

    def test_shape_3d(self) -> None:
        logits = np.zeros((2, 3, 4))
        targets = np.zeros((2, 3), dtype=np.int64)
        result = log_probs_from_logits(logits, targets)
        assert result.shape == (2, 3)


# ── Learning-rate schedule ────────────────────────────────────────────────


class TestWarmupCosineSchedule:
    """LR schedule tests."""

    @pytest.fixture()
    def config(self) -> LRScheduleConfig:
        return LRScheduleConfig(max_lr=1e-3, min_lr=1e-5, warmup_steps=100, total_steps=1000)

    def test_starts_at_zero(self, config: LRScheduleConfig) -> None:
        assert warmup_cosine_schedule(0, config) == 0.0

    def test_warmup_end(self, config: LRScheduleConfig) -> None:
        lr = warmup_cosine_schedule(100, config)
        assert lr == pytest.approx(config.max_lr, rel=1e-6)

    def test_ends_at_min(self, config: LRScheduleConfig) -> None:
        lr = warmup_cosine_schedule(999, config)
        assert lr == pytest.approx(config.min_lr, abs=1e-6)

    def test_beyond_total(self, config: LRScheduleConfig) -> None:
        assert warmup_cosine_schedule(2000, config) == config.min_lr

    def test_monotonic_decay(self, config: LRScheduleConfig) -> None:
        """After warmup, LR should monotonically decrease."""
        lrs = [warmup_cosine_schedule(s, config) for s in range(100, 1000)]
        for a, b in itertools.pairwise(lrs):
            assert a >= b - 1e-15


# ── Compute estimation ────────────────────────────────────────────────────


class TestComputeEstimation:
    """FLOPs, GPU-hours, Chinchilla."""

    def test_training_flops_formula(self) -> None:
        flops = estimate_training_flops(1_000_000, 1_000_000)
        assert flops == 6e12

    def test_gpu_hours_positive(self) -> None:
        flops = estimate_training_flops(7_000_000_000, int(2e12))
        hours = estimate_gpu_hours(flops)
        assert hours > 0

    def test_chinchilla_ratio(self) -> None:
        est = chinchilla_optimal(1.2e23)
        assert isinstance(est, ChinchillaEstimate)
        assert est.optimal_tokens / est.optimal_params == pytest.approx(20.0)

    def test_chinchilla_flops_consistency(self) -> None:
        """6 * N * D should ≈ C."""
        est = chinchilla_optimal(1e22)
        reconstructed = 6 * est.optimal_params * est.optimal_tokens
        assert reconstructed == pytest.approx(est.total_flops, rel=1e-6)


# ── Known model comparison ────────────────────────────────────────────────


class TestCompareKnownModels:
    """Smoke test for model comparison table."""

    def test_returns_list(self) -> None:
        models = compare_known_models()
        assert len(models) == 5
        assert models[0].model_name == "GPT-3"

    def test_over_trained_flag(self) -> None:
        models = compare_known_models()
        llama3 = next(m for m in models if m.model_name == "LLaMA-3 70B")
        assert llama3.is_over_trained  # 15T tokens >> Chinchilla optimal
