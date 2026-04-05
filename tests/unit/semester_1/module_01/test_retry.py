"""Tests for exponential backoff and retry strategies."""

import numpy as np

from src.semester_1.module_01_transformers.week_4_apis.retry import (
    JitterStrategy,
    RetryAnalysis,
    RetryConfig,
    compare_strategies,
    compute_delay,
    decorrelated_jitter_delay,
    equal_jitter_delay,
    expected_total_wait,
    exponential_delay,
    full_jitter_delay,
    retry_delay_for_attempt,
    should_retry,
    simulate_retry_delays,
)


class TestExponentialDelay:
    """Tests for the deterministic exponential backoff."""

    def test_attempt_zero(self) -> None:
        assert exponential_delay(0, base=1.0) == 1.0

    def test_doubling(self) -> None:
        for n in range(5):
            expected = min(1.0 * 2**n, 60.0)
            assert exponential_delay(n) == expected

    def test_cap_respected(self) -> None:
        assert exponential_delay(100, base=1.0, cap=10.0) == 10.0

    def test_custom_base(self) -> None:
        assert exponential_delay(0, base=2.0) == 2.0
        assert exponential_delay(1, base=2.0) == 4.0


class TestFullJitter:
    """Tests for full jitter strategy."""

    def test_within_bounds(self) -> None:
        rng = np.random.default_rng(42)
        for n in range(10):
            upper = exponential_delay(n)
            d = full_jitter_delay(n, rng=rng)
            assert 0 <= d <= upper

    def test_mean_approximately_half(self) -> None:
        rng = np.random.default_rng(42)
        upper = exponential_delay(3)
        samples = [full_jitter_delay(3, rng=rng) for _ in range(10_000)]
        mean = np.mean(samples)
        np.testing.assert_allclose(mean, upper / 2, rtol=0.05)


class TestEqualJitter:
    """Tests for equal jitter strategy."""

    def test_within_bounds(self) -> None:
        rng = np.random.default_rng(42)
        for n in range(10):
            upper = exponential_delay(n)
            d = equal_jitter_delay(n, rng=rng)
            assert upper / 2 <= d <= upper

    def test_mean_approximately_three_quarters(self) -> None:
        rng = np.random.default_rng(42)
        upper = exponential_delay(3)
        samples = [equal_jitter_delay(3, rng=rng) for _ in range(10_000)]
        mean = np.mean(samples)
        np.testing.assert_allclose(mean, upper * 3 / 4, rtol=0.05)


class TestDecorrelatedJitter:
    """Tests for decorrelated jitter strategy."""

    def test_at_least_base(self) -> None:
        rng = np.random.default_rng(42)
        for _ in range(100):
            d = decorrelated_jitter_delay(5.0, base=1.0, rng=rng)
            assert d >= 1.0

    def test_respects_cap(self) -> None:
        rng = np.random.default_rng(42)
        for _ in range(100):
            d = decorrelated_jitter_delay(100.0, base=1.0, cap=10.0, rng=rng)
            assert d <= 10.0

    def test_low_prev_returns_base(self) -> None:
        d = decorrelated_jitter_delay(0.1, base=1.0)
        assert d == 1.0


class TestComputeDelay:
    """Tests for the unified compute_delay function."""

    def test_none_strategy_deterministic(self) -> None:
        d = compute_delay(2, JitterStrategy.NONE)
        assert d == exponential_delay(2)

    def test_full_strategy_stochastic(self) -> None:
        rng = np.random.default_rng(42)
        d = compute_delay(2, JitterStrategy.FULL, rng=rng)
        assert 0 <= d <= exponential_delay(2)

    def test_decorrelated_uses_prev_delay(self) -> None:
        rng = np.random.default_rng(42)
        d = compute_delay(2, JitterStrategy.DECORRELATED, prev_delay=5.0, rng=rng)
        assert d >= 1.0


class TestExpectedTotalWait:
    """Tests for closed-form expected wait analysis."""

    def test_no_jitter_exact(self) -> None:
        """Sum of 1 + 2 + 4 + 8 + 16 = 31."""
        e = expected_total_wait(5, JitterStrategy.NONE)
        np.testing.assert_allclose(e, 31.0)

    def test_full_jitter_half(self) -> None:
        """Full jitter: half of no-jitter."""
        e = expected_total_wait(5, JitterStrategy.FULL)
        np.testing.assert_allclose(e, 15.5)

    def test_equal_jitter_three_quarters(self) -> None:
        """Equal jitter: 3/4 of no-jitter."""
        e = expected_total_wait(5, JitterStrategy.EQUAL)
        np.testing.assert_allclose(e, 23.25)

    def test_single_attempt(self) -> None:
        e = expected_total_wait(1, JitterStrategy.NONE)
        assert e == 1.0


class TestSimulateRetryDelays:
    """Tests for Monte Carlo simulation."""

    def test_output_shape(self) -> None:
        result = simulate_retry_delays(JitterStrategy.FULL, 3, 100)
        assert result.shape == (100,)

    def test_all_positive(self) -> None:
        result = simulate_retry_delays(JitterStrategy.FULL, 3, 100)
        assert np.all(result > 0)

    def test_mean_close_to_expected(self) -> None:
        rng = np.random.default_rng(42)
        expected = expected_total_wait(5, JitterStrategy.FULL)
        result = simulate_retry_delays(
            JitterStrategy.FULL,
            5,
            50_000,
            rng=rng,
        )
        np.testing.assert_allclose(np.mean(result), expected, rtol=0.05)


class TestCompareStrategies:
    """Tests for strategy comparison."""

    def test_returns_all_strategies(self) -> None:
        results = compare_strategies(max_attempts=3, num_simulations=100)
        assert len(results) == len(JitterStrategy)

    def test_result_types(self) -> None:
        results = compare_strategies(max_attempts=3, num_simulations=100)
        for r in results:
            assert isinstance(r, RetryAnalysis)
            assert r.simulated_mean > 0


class TestRetryConfig:
    """Tests for retry configuration."""

    def test_default_config(self) -> None:
        config = RetryConfig()
        assert config.max_attempts == 3
        assert config.strategy == JitterStrategy.FULL

    def test_should_retry_on_429(self) -> None:
        config = RetryConfig()
        assert should_retry(429, 0, config) is True

    def test_should_not_retry_on_200(self) -> None:
        config = RetryConfig()
        assert should_retry(200, 0, config) is False

    def test_should_not_retry_on_last_attempt(self) -> None:
        config = RetryConfig(max_attempts=3)
        assert should_retry(429, 2, config) is False

    def test_retry_delay_positive(self) -> None:
        config = RetryConfig()
        d = retry_delay_for_attempt(0, config)
        assert d >= 0
