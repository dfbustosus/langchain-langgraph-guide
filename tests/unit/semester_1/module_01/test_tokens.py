"""Tests for token estimation and cost computation."""

import numpy as np

from src.semester_1.module_01_transformers.week_4_apis.tokens import (
    ContentType,
    CostTracker,
    MonthlyEstimate,
    RequestCost,
    compute_request_cost,
    estimate_tokens_by_chars,
    estimate_tokens_by_words,
    estimate_tokens_ensemble,
    estimation_error_analysis,
    project_monthly_cost,
)


class TestEstimateTokensByChars:
    """Tests for character-based token estimation."""

    def test_empty_string(self) -> None:
        # Minimum 1 token
        assert estimate_tokens_by_chars("") == 1

    def test_single_char(self) -> None:
        assert estimate_tokens_by_chars("a") == 1

    def test_english_prose(self) -> None:
        text = "Hello world, this is a test."  # 27 chars → ceil(27/4) = 7
        assert estimate_tokens_by_chars(text) == 7

    def test_source_code_ratio(self) -> None:
        text = "x" * 35  # 35 chars / 3.5 = 10
        result = estimate_tokens_by_chars(text, ContentType.SOURCE_CODE)
        assert result == 10

    def test_cjk_ratio(self) -> None:
        text = "你" * 15  # 15 chars / 1.5 = 10
        result = estimate_tokens_by_chars(text, ContentType.CJK_TEXT)
        assert result == 10

    def test_scales_linearly(self) -> None:
        short = estimate_tokens_by_chars("a" * 100)
        long = estimate_tokens_by_chars("a" * 200)
        assert long == 2 * short


class TestEstimateTokensByWords:
    """Tests for word-based token estimation."""

    def test_empty_string(self) -> None:
        assert estimate_tokens_by_words("") == 0

    def test_single_word(self) -> None:
        assert estimate_tokens_by_words("hello") == 2  # ceil(1 * 1.3) = 2

    def test_ten_words(self) -> None:
        text = " ".join(["word"] * 10)
        assert estimate_tokens_by_words(text) == 13  # ceil(10 * 1.3)


class TestEstimateTokensEnsemble:
    """Tests for the ensemble (average) estimator."""

    def test_between_char_and_word(self) -> None:
        text = "This is a sample text with several words in it."
        c = estimate_tokens_by_chars(text)
        w = estimate_tokens_by_words(text)
        e = estimate_tokens_ensemble(text)
        assert min(c, w) <= e <= max(c, w)

    def test_non_empty_gives_at_least_one(self) -> None:
        assert estimate_tokens_ensemble("a") >= 1


class TestComputeRequestCost:
    """Tests for request cost computation."""

    def test_zero_tokens(self) -> None:
        cost = compute_request_cost(0, 0, 2.50, 10.00)
        assert cost.total_cost == 0.0

    def test_input_only(self) -> None:
        cost = compute_request_cost(1_000_000, 0, 2.50, 10.00)
        np.testing.assert_allclose(cost.input_cost, 2.50)
        assert cost.output_cost == 0.0
        np.testing.assert_allclose(cost.total_cost, 2.50)

    def test_output_only(self) -> None:
        cost = compute_request_cost(0, 1_000_000, 2.50, 10.00)
        np.testing.assert_allclose(cost.output_cost, 10.00)
        assert cost.input_cost == 0.0

    def test_mixed(self) -> None:
        cost = compute_request_cost(1_000_000, 1_000_000, 2.50, 10.00)
        np.testing.assert_allclose(cost.total_cost, 12.50)

    def test_token_counts_preserved(self) -> None:
        cost = compute_request_cost(500, 200, 1.0, 1.0)
        assert cost.input_tokens == 500
        assert cost.output_tokens == 200


class TestCostTracker:
    """Tests for running cost tracker."""

    def test_initial_state(self) -> None:
        t = CostTracker()
        assert t.total_cost == 0.0
        assert t.request_count == 0

    def test_record_accumulates(self) -> None:
        t = CostTracker()
        c1 = RequestCost(100, 50, 0.001, 0.002, 0.003)
        c2 = RequestCost(200, 100, 0.002, 0.004, 0.006)
        t.record(c1)
        t.record(c2)
        assert t.request_count == 2
        np.testing.assert_allclose(t.total_cost, 0.009)
        assert t.total_input_tokens == 300
        assert t.total_output_tokens == 150

    def test_budget_remaining(self) -> None:
        t = CostTracker(budget=1.0)
        t.record(RequestCost(0, 0, 0, 0, 0.40))
        np.testing.assert_allclose(t.budget_remaining, 0.60)

    def test_budget_exceeded(self) -> None:
        t = CostTracker(budget=0.10)
        t.record(RequestCost(0, 0, 0, 0, 0.15))
        assert t.budget_exceeded is True

    def test_no_budget(self) -> None:
        t = CostTracker()
        assert t.budget_remaining is None
        assert t.budget_exceeded is False

    def test_avg_cost_per_request(self) -> None:
        t = CostTracker()
        t.record(RequestCost(0, 0, 0, 0, 0.10))
        t.record(RequestCost(0, 0, 0, 0, 0.20))
        np.testing.assert_allclose(t.avg_cost_per_request, 0.15)

    def test_avg_cost_zero_requests(self) -> None:
        t = CostTracker()
        assert t.avg_cost_per_request == 0.0


class TestProjectMonthlyCost:
    """Tests for monthly cost projection."""

    def test_basic_projection(self) -> None:
        est = project_monthly_cost(
            daily_requests=100,
            avg_input_tokens=1000,
            avg_output_tokens=500,
            input_price_per_million=2.50,
            output_price_per_million=10.00,
        )
        assert isinstance(est, MonthlyEstimate)
        assert est.monthly_cost == est.daily_cost * 30
        assert est.daily_cost == est.cost_per_request * 100

    def test_zero_requests(self) -> None:
        est = project_monthly_cost(0, 1000, 500, 2.50, 10.00)
        assert est.monthly_cost == 0.0


class TestEstimationErrorAnalysis:
    """Tests for estimation accuracy evaluation."""

    def test_perfect_char_estimate(self) -> None:
        """When ground truth matches char-estimate exactly."""
        texts = ["a" * 400]
        true_counts = [100]  # 400 / 4 = 100
        result = estimation_error_analysis(texts, true_counts)
        np.testing.assert_allclose(result["char_mae"], 0.0, atol=0.1)

    def test_returns_all_metrics(self) -> None:
        texts = ["Hello world", "Another test sentence here"]
        true_counts = [3, 5]
        result = estimation_error_analysis(texts, true_counts)
        expected_keys = {
            "char_mae",
            "char_mape_pct",
            "char_correlation",
            "word_mae",
            "word_mape_pct",
            "word_correlation",
        }
        assert set(result.keys()) == expected_keys
