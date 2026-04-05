"""Exponential backoff and retry strategies with jitter.

Implements the retry strategies analysed in the AWS Architecture Blog
(2015) for handling transient failures in distributed systems.  Each
strategy is derived from first principles with expected-value and
variance analysis.

Mathematical Foundation
-----------------------
**Base exponential backoff** for attempt n:

    delay(n) = min(base * 2^n, cap)

This is deterministic and therefore susceptible to *thundering herd*
when many clients retry simultaneously.

**Full jitter** (recommended in most production systems):

    delay(n) = Uniform(0, min(base * 2^n, cap))

    E[delay(n)] = min(base * 2^n, cap) / 2
    Var[delay(n)] = min(base * 2^n, cap)^2 / 12

**Equal jitter** (balanced determinism and randomness):

    temp = min(base * 2^n, cap)
    delay(n) = temp/2 + Uniform(0, temp/2)

    E[delay(n)] = 3/4 * min(base * 2^n, cap)
    Var[delay(n)] = min(base * 2^n, cap)^2 / 48

**Decorrelated jitter** (state-dependent):

    delay(n) = Uniform(base, min(prev_delay * 3, cap))

The decorrelated strategy adapts to observed delays and provides good
collision avoidance without requiring knowledge of other clients.

**Expected total wait** time after N attempts with full jitter:

    E[T_N] = base * (2^N - 1) / 2     (when cap >> base * 2^N)

References
----------
- "Exponential Backoff And Jitter" (AWS Architecture Blog, 2015)
- "Ethernet CSMA/CD" (IEEE 802.3) — original backoff algorithm
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, auto
from typing import TYPE_CHECKING, cast

import numpy as np

if TYPE_CHECKING:
    from numpy.typing import NDArray


# ---------------------------------------------------------------------------
# Strategy enumeration
# ---------------------------------------------------------------------------


class JitterStrategy(Enum):
    """Available jitter strategies for exponential backoff."""

    NONE = auto()
    FULL = auto()
    EQUAL = auto()
    DECORRELATED = auto()


# ---------------------------------------------------------------------------
# Core delay computation
# ---------------------------------------------------------------------------


def exponential_delay(
    attempt: int,
    base: float = 1.0,
    cap: float = 60.0,
) -> float:
    """Deterministic exponential backoff delay.

    .. math::
        d(n) = \\min(b \\cdot 2^n,\\; c)

    Args:
        attempt: Zero-indexed attempt number.
        base: Base delay in seconds.
        cap: Maximum delay in seconds.

    Returns:
        Delay in seconds.
    """
    return min(base * (2.0**attempt), cap)


def full_jitter_delay(
    attempt: int,
    base: float = 1.0,
    cap: float = 60.0,
    rng: np.random.Generator | None = None,
) -> float:
    """Full-jitter exponential backoff.

    .. math::
        d(n) = \\text{Uniform}\\bigl(0,\\; \\min(b \\cdot 2^n, c)\\bigr)

    Args:
        attempt: Zero-indexed attempt number.
        base: Base delay in seconds.
        cap: Maximum delay in seconds.
        rng: NumPy random generator.

    Returns:
        Delay in seconds.
    """
    if rng is None:
        rng = np.random.default_rng()
    upper = exponential_delay(attempt, base, cap)
    return float(rng.uniform(0, upper))


def equal_jitter_delay(
    attempt: int,
    base: float = 1.0,
    cap: float = 60.0,
    rng: np.random.Generator | None = None,
) -> float:
    """Equal-jitter exponential backoff.

    .. math::
        \\text{temp} = \\min(b \\cdot 2^n, c), \\quad
        d(n) = \\tfrac{\\text{temp}}{2} + \\text{Uniform}(0, \\tfrac{\\text{temp}}{2})

    Args:
        attempt: Zero-indexed attempt number.
        base: Base delay in seconds.
        cap: Maximum delay in seconds.
        rng: NumPy random generator.

    Returns:
        Delay in seconds.
    """
    if rng is None:
        rng = np.random.default_rng()
    temp = exponential_delay(attempt, base, cap)
    return temp / 2 + float(rng.uniform(0, temp / 2))


def decorrelated_jitter_delay(
    prev_delay: float,
    base: float = 1.0,
    cap: float = 60.0,
    rng: np.random.Generator | None = None,
) -> float:
    """Decorrelated-jitter exponential backoff.

    .. math::
        d(n) = \\text{Uniform}\\bigl(b,\\; \\min(d_{n-1} \\cdot 3, c)\\bigr)

    Args:
        prev_delay: Previous delay (use *base* for the first attempt).
        base: Base delay in seconds.
        cap: Maximum delay in seconds.
        rng: NumPy random generator.

    Returns:
        Delay in seconds.
    """
    if rng is None:
        rng = np.random.default_rng()
    upper = min(prev_delay * 3, cap)
    if upper <= base:
        return base
    return float(rng.uniform(base, upper))


# ---------------------------------------------------------------------------
# Unified delay function
# ---------------------------------------------------------------------------


def compute_delay(
    attempt: int,
    strategy: JitterStrategy,
    base: float = 1.0,
    cap: float = 60.0,
    prev_delay: float | None = None,
    rng: np.random.Generator | None = None,
) -> float:
    """Compute retry delay for a given strategy.

    Args:
        attempt: Zero-indexed attempt number.
        strategy: Jitter strategy.
        base: Base delay in seconds.
        cap: Maximum delay in seconds.
        prev_delay: Previous delay (required for DECORRELATED).
        rng: NumPy random generator.

    Returns:
        Delay in seconds.
    """
    if strategy == JitterStrategy.NONE:
        return exponential_delay(attempt, base, cap)
    if strategy == JitterStrategy.FULL:
        return full_jitter_delay(attempt, base, cap, rng)
    if strategy == JitterStrategy.EQUAL:
        return equal_jitter_delay(attempt, base, cap, rng)
    # DECORRELATED
    pd = prev_delay if prev_delay is not None else base
    return decorrelated_jitter_delay(pd, base, cap, rng)


# ---------------------------------------------------------------------------
# Statistical analysis
# ---------------------------------------------------------------------------


def expected_total_wait(
    max_attempts: int,
    strategy: JitterStrategy,
    base: float = 1.0,
    cap: float = 60.0,
) -> float:
    r"""Closed-form expected total wait time after *max_attempts* retries.

    For **no jitter** (deterministic):

    .. math::
        E[T] = \sum_{n=0}^{N-1} \min(b \cdot 2^n, c)

    For **full jitter**:

    .. math::
        E[T] = \sum_{n=0}^{N-1} \frac{\min(b \cdot 2^n, c)}{2}

    For **equal jitter**:

    .. math::
        E[T] = \sum_{n=0}^{N-1} \frac{3}{4} \min(b \cdot 2^n, c)

    For **decorrelated jitter** no simple closed form exists;
    we approximate with the mean of Uniform(base, prev*3).

    Args:
        max_attempts: Number of retry attempts.
        strategy: Jitter strategy.
        base: Base delay in seconds.
        cap: Maximum delay in seconds.

    Returns:
        Expected total wait in seconds.
    """
    total = 0.0
    prev = base
    for n in range(max_attempts):
        raw = exponential_delay(n, base, cap)
        if strategy == JitterStrategy.NONE:
            total += raw
        elif strategy == JitterStrategy.FULL:
            total += raw / 2.0
        elif strategy == JitterStrategy.EQUAL:
            total += raw * 3.0 / 4.0
        else:
            upper = min(prev * 3, cap)
            mean = (base + upper) / 2.0 if upper > base else base
            total += mean
            prev = mean
    return total


def simulate_retry_delays(
    strategy: JitterStrategy,
    max_attempts: int,
    num_simulations: int = 10_000,
    base: float = 1.0,
    cap: float = 60.0,
    rng: np.random.Generator | None = None,
) -> NDArray[np.floating]:
    """Monte Carlo simulation of total wait times.

    Args:
        strategy: Jitter strategy.
        max_attempts: Number of attempts per simulation.
        num_simulations: Number of independent simulations.
        base: Base delay in seconds.
        cap: Maximum delay in seconds.
        rng: NumPy random generator.

    Returns:
        Array of shape ``(num_simulations,)`` with total wait times.
    """
    if rng is None:
        rng = np.random.default_rng(42)

    totals = np.zeros(num_simulations, dtype=np.float64)

    for sim in range(num_simulations):
        total = 0.0
        prev = base
        for attempt in range(max_attempts):
            d = compute_delay(attempt, strategy, base, cap, prev, rng)
            total += d
            prev = d
        totals[sim] = total

    return cast("NDArray[np.floating]", totals)


# ---------------------------------------------------------------------------
# Strategy comparison
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RetryAnalysis:
    """Statistical summary of a retry strategy."""

    strategy: str
    max_attempts: int
    expected_total: float
    simulated_mean: float
    simulated_std: float
    simulated_p50: float
    simulated_p95: float
    simulated_p99: float


def compare_strategies(
    max_attempts: int = 5,
    base: float = 1.0,
    cap: float = 60.0,
    num_simulations: int = 10_000,
    rng: np.random.Generator | None = None,
) -> list[RetryAnalysis]:
    """Compare all jitter strategies via analytics and simulation.

    Args:
        max_attempts: Retry count.
        base: Base delay.
        cap: Maximum delay.
        num_simulations: Monte Carlo runs per strategy.
        rng: NumPy random generator.

    Returns:
        List of analysis results, one per strategy.
    """
    if rng is None:
        rng = np.random.default_rng(42)

    results: list[RetryAnalysis] = []
    for strat in JitterStrategy:
        expected = expected_total_wait(max_attempts, strat, base, cap)
        sim = simulate_retry_delays(strat, max_attempts, num_simulations, base, cap, rng)
        results.append(
            RetryAnalysis(
                strategy=strat.name.lower(),
                max_attempts=max_attempts,
                expected_total=expected,
                simulated_mean=float(np.mean(sim)),
                simulated_std=float(np.std(sim)),
                simulated_p50=float(np.percentile(sim, 50)),
                simulated_p95=float(np.percentile(sim, 95)),
                simulated_p99=float(np.percentile(sim, 99)),
            )
        )
    return results


# ---------------------------------------------------------------------------
# Retry executor (protocol-level, no real HTTP)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RetryConfig:
    """Configuration for the retry executor."""

    max_attempts: int = 3
    base_delay: float = 1.0
    max_delay: float = 60.0
    strategy: JitterStrategy = JitterStrategy.FULL
    retryable_status_codes: frozenset[int] = frozenset({429, 500, 502, 503, 504})


def should_retry(status_code: int, attempt: int, config: RetryConfig) -> bool:
    """Determine whether to retry a failed request.

    Args:
        status_code: HTTP status code of the response.
        attempt: Current attempt number (0-indexed).
        config: Retry configuration.

    Returns:
        True if the request should be retried.
    """
    if attempt >= config.max_attempts - 1:
        return False
    return status_code in config.retryable_status_codes


def retry_delay_for_attempt(
    attempt: int,
    config: RetryConfig,
    prev_delay: float | None = None,
    rng: np.random.Generator | None = None,
) -> float:
    """Compute the delay before retrying.

    Args:
        attempt: Current attempt number (0-indexed).
        config: Retry configuration.
        prev_delay: Previous delay (for decorrelated jitter).
        rng: NumPy random generator.

    Returns:
        Seconds to wait before next attempt.
    """
    return compute_delay(
        attempt, config.strategy, config.base_delay, config.max_delay, prev_delay, rng
    )
