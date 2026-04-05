"""Token estimation and cost computation.

Provides tokenizer-independent heuristics for estimating token counts
and accurate cost tracking across LLM providers.

Mathematical Foundation
-----------------------
Without access to a provider's exact tokenizer, token counts can be
estimated from character and word statistics.

**Character ratio** (empirical, English text on BPE tokenizers):

    tokens ≈ ceil(characters / R)

where the ratio R depends on content type:

    English prose:   R ≈ 4.0   (OpenAI, Anthropic)
    Source code:     R ≈ 3.5
    CJK text:       R ≈ 1.5
    Mixed/markdown:  R ≈ 3.7

**Word-based estimate**:

    tokens ≈ ceil(words * 1.3)

This is less accurate but useful for quick estimates.

**Cost computation**:

    cost = (n_in * p_in + n_out * p_out) / 10^6

where p_in and p_out are provider-specific per-million-token prices.

**Monthly budget planning** for a service with Q daily queries, average
I input tokens and O output tokens per query:

    monthly_cost = 30 * Q * (I * p_in + O * p_out) / 10^6

References
----------
- OpenAI Tokenizer (tiktoken) statistics
- Anthropic tokenizer documentation
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum, auto
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from numpy.typing import NDArray


# ---------------------------------------------------------------------------
# Content type ratios
# ---------------------------------------------------------------------------


class ContentType(Enum):
    """Content categories with different token densities."""

    ENGLISH_PROSE = auto()
    SOURCE_CODE = auto()
    CJK_TEXT = auto()
    MIXED_MARKDOWN = auto()


#: Empirical characters-per-token ratios.
CHAR_RATIOS: dict[ContentType, float] = {
    ContentType.ENGLISH_PROSE: 4.0,
    ContentType.SOURCE_CODE: 3.5,
    ContentType.CJK_TEXT: 1.5,
    ContentType.MIXED_MARKDOWN: 3.7,
}


# ---------------------------------------------------------------------------
# Token estimation
# ---------------------------------------------------------------------------


def estimate_tokens_by_chars(
    text: str,
    content_type: ContentType = ContentType.ENGLISH_PROSE,
) -> int:
    """Estimate token count from character length.

    .. math::
        \\hat{n} = \\lceil |\\text{text}| / R \\rceil

    Args:
        text: Input text.
        content_type: Content category for ratio selection.

    Returns:
        Estimated token count.
    """
    ratio = CHAR_RATIOS[content_type]
    return max(1, math.ceil(len(text) / ratio))


def estimate_tokens_by_words(text: str) -> int:
    """Estimate token count from word count.

    .. math::
        \\hat{n} = \\lceil |\\text{words}| \\times 1.3 \\rceil

    Args:
        text: Input text.

    Returns:
        Estimated token count.
    """
    words = text.split()
    if not words:
        return 0
    return max(1, math.ceil(len(words) * 1.3))


def estimate_tokens_ensemble(text: str) -> int:
    """Estimate token count by averaging character and word methods.

    Takes the mean of the char-based and word-based estimates (both using
    English prose assumptions) for a more robust approximation.

    Args:
        text: Input text.

    Returns:
        Estimated token count.
    """
    c = estimate_tokens_by_chars(text, ContentType.ENGLISH_PROSE)
    w = estimate_tokens_by_words(text)
    return max(1, (c + w) // 2)


# ---------------------------------------------------------------------------
# Cost computation
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RequestCost:
    """Itemised cost breakdown for a single LLM request.

    Attributes:
        input_tokens: Counted or estimated input tokens.
        output_tokens: Counted or estimated output tokens.
        input_cost: USD cost for input tokens.
        output_cost: USD cost for output tokens.
        total_cost: Total USD cost.
    """

    input_tokens: int
    output_tokens: int
    input_cost: float
    output_cost: float
    total_cost: float


def compute_request_cost(
    input_tokens: int,
    output_tokens: int,
    input_price_per_million: float,
    output_price_per_million: float,
) -> RequestCost:
    """Compute the itemised cost for one request.

    Args:
        input_tokens: Number of input tokens.
        output_tokens: Number of output tokens.
        input_price_per_million: USD per 1M input tokens.
        output_price_per_million: USD per 1M output tokens.

    Returns:
        Itemised cost record.
    """
    in_cost = input_tokens * input_price_per_million / 1e6
    out_cost = output_tokens * output_price_per_million / 1e6
    return RequestCost(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        input_cost=in_cost,
        output_cost=out_cost,
        total_cost=in_cost + out_cost,
    )


# ---------------------------------------------------------------------------
# Cost tracker
# ---------------------------------------------------------------------------


@dataclass
class CostTracker:
    """Running total of token usage and costs across requests.

    Attributes:
        total_input_tokens: Cumulative input tokens.
        total_output_tokens: Cumulative output tokens.
        total_cost: Cumulative USD cost.
        request_count: Number of tracked requests.
        budget: Optional spending cap in USD.
    """

    total_input_tokens: int = 0
    total_output_tokens: int = 0
    total_cost: float = 0.0
    request_count: int = 0
    budget: float | None = None

    def record(self, cost: RequestCost) -> None:
        """Record a completed request."""
        self.total_input_tokens += cost.input_tokens
        self.total_output_tokens += cost.output_tokens
        self.total_cost += cost.total_cost
        self.request_count += 1

    @property
    def budget_remaining(self) -> float | None:
        """Remaining budget, or None if no cap is set."""
        if self.budget is None:
            return None
        return max(0.0, self.budget - self.total_cost)

    @property
    def budget_exceeded(self) -> bool:
        """True if spending has exceeded the budget."""
        if self.budget is None:
            return False
        return self.total_cost > self.budget

    @property
    def avg_cost_per_request(self) -> float:
        """Average cost per request."""
        if self.request_count == 0:
            return 0.0
        return self.total_cost / self.request_count


# ---------------------------------------------------------------------------
# Budget planning
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MonthlyEstimate:
    """Projected monthly cost for a workload."""

    daily_requests: int
    avg_input_tokens: int
    avg_output_tokens: int
    cost_per_request: float
    daily_cost: float
    monthly_cost: float


def project_monthly_cost(
    daily_requests: int,
    avg_input_tokens: int,
    avg_output_tokens: int,
    input_price_per_million: float,
    output_price_per_million: float,
) -> MonthlyEstimate:
    """Project monthly cost for a sustained workload.

    .. math::
        C_{\\text{month}} = 30 \\times Q \\times
        \\frac{I \\cdot p_{\\text{in}} + O \\cdot p_{\\text{out}}}{10^6}

    Args:
        daily_requests: Queries per day.
        avg_input_tokens: Average input tokens per query.
        avg_output_tokens: Average output tokens per query.
        input_price_per_million: USD per 1M input tokens.
        output_price_per_million: USD per 1M output tokens.

    Returns:
        Monthly cost projection.
    """
    per_req = compute_request_cost(
        avg_input_tokens,
        avg_output_tokens,
        input_price_per_million,
        output_price_per_million,
    )
    daily = daily_requests * per_req.total_cost
    return MonthlyEstimate(
        daily_requests=daily_requests,
        avg_input_tokens=avg_input_tokens,
        avg_output_tokens=avg_output_tokens,
        cost_per_request=per_req.total_cost,
        daily_cost=daily,
        monthly_cost=daily * 30,
    )


# ---------------------------------------------------------------------------
# Estimation accuracy analysis
# ---------------------------------------------------------------------------


def estimation_error_analysis(
    texts: list[str],
    true_token_counts: list[int],
) -> dict[str, float]:
    """Evaluate accuracy of heuristic estimators against ground truth.

    Computes MAE, MAPE, and correlation for both the character-based
    and word-based estimators.

    Args:
        texts: Sample texts.
        true_token_counts: Actual token counts (e.g. from tiktoken).

    Returns:
        Dictionary with error metrics for each estimator.
    """
    true = np.array(true_token_counts, dtype=np.float64)
    char_est = np.array(
        [estimate_tokens_by_chars(t) for t in texts],
        dtype=np.float64,
    )
    word_est = np.array(
        [estimate_tokens_by_words(t) for t in texts],
        dtype=np.float64,
    )

    def _metrics(
        pred: NDArray[np.floating],
        actual: NDArray[np.floating],
    ) -> dict[str, float]:
        mae = float(np.mean(np.abs(pred - actual)))
        mape = float(np.mean(np.abs((pred - actual) / np.maximum(actual, 1)))) * 100
        corr = float(np.corrcoef(pred, actual)[0, 1]) if len(actual) > 1 else 1.0
        return {"mae": mae, "mape_pct": mape, "correlation": corr}

    char_m = _metrics(char_est, true)
    word_m = _metrics(word_est, true)

    return {
        "char_mae": char_m["mae"],
        "char_mape_pct": char_m["mape_pct"],
        "char_correlation": char_m["correlation"],
        "word_mae": word_m["mae"],
        "word_mape_pct": word_m["mape_pct"],
        "word_correlation": word_m["correlation"],
    }
