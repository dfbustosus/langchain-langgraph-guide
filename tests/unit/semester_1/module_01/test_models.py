"""Tests for the LLM model registry and cost estimation."""

import numpy as np

from src.semester_1.module_01_transformers.week_4_apis.models import (
    MODEL_REGISTRY,
    ModelComparison,
    ModelInfo,
    batch_cost_estimate,
    cheapest_capable_model,
    compare_models_for_workload,
    cost_matrix,
    estimate_request_cost,
)


class TestModelRegistry:
    """Tests for the MODEL_REGISTRY data."""

    def test_registry_not_empty(self) -> None:
        assert len(MODEL_REGISTRY) > 0

    def test_known_models_present(self) -> None:
        assert "gpt-4o" in MODEL_REGISTRY
        assert "claude-sonnet-4-20250514" in MODEL_REGISTRY
        assert "o1" in MODEL_REGISTRY
        assert "qwen2.5:72b" in MODEL_REGISTRY
        assert "gemini-1.5-pro" in MODEL_REGISTRY

    def test_all_entries_are_model_info(self) -> None:
        for info in MODEL_REGISTRY.values():
            assert isinstance(info, ModelInfo)

    def test_context_windows_positive(self) -> None:
        for info in MODEL_REGISTRY.values():
            assert info.context_window > 0

    def test_pricing_non_negative(self) -> None:
        for info in MODEL_REGISTRY.values():
            assert info.pricing.input_per_million >= 0
            assert info.pricing.output_per_million >= 0

    def test_max_output_tokens_positive(self) -> None:
        for info in MODEL_REGISTRY.values():
            assert info.capabilities.max_output_tokens > 0


class TestEstimateRequestCost:
    """Tests for estimate_request_cost."""

    def test_zero_tokens_zero_cost(self) -> None:
        model = MODEL_REGISTRY["gpt-4o"]
        assert estimate_request_cost(model, 0, 0) == 0.0

    def test_positive_cost(self) -> None:
        model = MODEL_REGISTRY["gpt-4o"]
        cost = estimate_request_cost(model, 1000, 500)
        assert cost > 0

    def test_cost_scales_linearly(self) -> None:
        model = MODEL_REGISTRY["gpt-4o"]
        cost_1 = estimate_request_cost(model, 1000, 500)
        cost_2 = estimate_request_cost(model, 2000, 1000)
        np.testing.assert_allclose(cost_2, cost_1 * 2, rtol=1e-10)

    def test_cached_pricing(self) -> None:
        model = MODEL_REGISTRY["gpt-4o"]
        assert model.pricing.cached_input_per_million is not None
        regular = estimate_request_cost(model, 1000, 0)
        cached = estimate_request_cost(model, 1000, 0, use_cache=True)
        assert cached < regular

    def test_local_model_free(self) -> None:
        model = MODEL_REGISTRY["llama3.3:70b"]
        cost = estimate_request_cost(model, 10000, 5000)
        assert cost == 0.0

    def test_known_cost_value(self) -> None:
        """GPT-4o: $2.50/M input, $10.00/M output."""
        model = MODEL_REGISTRY["gpt-4o"]
        cost = estimate_request_cost(model, 1_000_000, 1_000_000)
        np.testing.assert_allclose(cost, 12.50, rtol=1e-10)


class TestBatchCostEstimate:
    """Tests for batch_cost_estimate."""

    def test_empty_batch(self) -> None:
        model = MODEL_REGISTRY["gpt-4o"]
        assert batch_cost_estimate(model, []) == 0.0

    def test_batch_equals_sum_of_individual(self) -> None:
        model = MODEL_REGISTRY["gpt-4o"]
        reqs = [(1000, 500), (2000, 800), (500, 200)]
        batch = batch_cost_estimate(model, reqs)
        individual = sum(estimate_request_cost(model, i, o) for i, o in reqs)
        np.testing.assert_allclose(batch, individual, rtol=1e-10)


class TestCompareModels:
    """Tests for compare_models_for_workload."""

    def test_basic_comparison(self) -> None:
        a = MODEL_REGISTRY["gpt-4o"]
        b = MODEL_REGISTRY["gpt-4o-mini"]
        cmp = compare_models_for_workload(a, b, 1000, 500)
        assert isinstance(cmp, ModelComparison)
        assert cmp.cost_a > cmp.cost_b  # GPT-4o is more expensive

    def test_context_fit(self) -> None:
        a = MODEL_REGISTRY["gpt-4o"]
        cmp = compare_models_for_workload(a, a, 100, 100)
        assert cmp.context_fits_a is True

    def test_context_overflow(self) -> None:
        a = MODEL_REGISTRY["gpt-4o"]
        b = MODEL_REGISTRY["gpt-4o"]
        cmp = compare_models_for_workload(a, b, 200_000, 50_000)
        assert cmp.context_fits_a is False


class TestCostMatrix:
    """Tests for cost_matrix."""

    def test_output_shape(self) -> None:
        models = [MODEL_REGISTRY["gpt-4o"], MODEL_REGISTRY["gpt-4o-mini"]]
        result = cost_matrix(models, 1000, 500)
        assert result.shape == (2,)

    def test_output_non_negative(self) -> None:
        models = list(MODEL_REGISTRY.values())
        result = cost_matrix(models, 1000, 500)
        assert np.all(result >= 0)


class TestCheapestCapableModel:
    """Tests for cheapest_capable_model."""

    def test_finds_cheapest_with_tools(self) -> None:
        result = cheapest_capable_model({"supports_tools"}, 1000, 500)
        assert result is not None
        assert result.capabilities.supports_tools is True

    def test_no_match_returns_none(self) -> None:
        # Require a capability that doesn't exist
        result = cheapest_capable_model({"supports_teleportation"}, 1000, 500)
        assert result is None

    def test_respects_context_window(self) -> None:
        # Tokens exceed all context windows → no match
        result = cheapest_capable_model(set(), 10_000_000, 10_000_000)
        assert result is None
