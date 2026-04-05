"""Tests for Week 3 inference profiling utilities."""

from __future__ import annotations

import numpy as np

from src.semester_1.module_01_transformers.week_3_inference.profiling import (
    InferenceRequest,
    benchmark_decoding_latency,
    benchmark_provider_inference,
    estimate_decode_tokens_per_second,
    estimate_ttft_ms,
    simulate_continuous_batching,
)
from src.semester_1.module_01_transformers.week_4_apis.models import MODEL_REGISTRY


class TestEstimateTTFT:
    def test_increases_with_prompt_length(self) -> None:
        model = MODEL_REGISTRY["gpt-4o-mini"]
        short = estimate_ttft_ms(model, 256)
        long = estimate_ttft_ms(model, 4096)
        assert long > short


class TestEstimateDecodeTokensPerSecond:
    def test_smaller_model_is_faster(self) -> None:
        small = MODEL_REGISTRY["gpt-4o-mini"]
        large = MODEL_REGISTRY["o1"]
        assert estimate_decode_tokens_per_second(small, 2048) > estimate_decode_tokens_per_second(
            large, 2048
        )


class TestBenchmarkProviderInference:
    def test_returns_sorted_benchmarks(self) -> None:
        models = [MODEL_REGISTRY["o1"], MODEL_REGISTRY["gpt-4o-mini"]]
        rows = benchmark_provider_inference(models, 1000, 300)
        assert len(rows) == 2
        assert rows[0].estimated_end_to_end_ms <= rows[1].estimated_end_to_end_ms

    def test_costs_non_negative(self) -> None:
        rows = benchmark_provider_inference([MODEL_REGISTRY["llama3.3:70b"]], 500, 200)
        assert rows[0].estimated_cost_usd >= 0.0


class TestBenchmarkDecodingLatency:
    def test_returns_all_strategies(self) -> None:
        logits = np.random.default_rng(0).normal(0, 1, (16, 32))
        rows = benchmark_decoding_latency(logits, num_runs=10, rng=np.random.default_rng(1))
        names = {row.strategy for row in rows}
        assert names == {"greedy", "temperature", "top-k", "top-p"}
        assert all(row.mean_latency_ms >= 0.0 for row in rows)


class TestContinuousBatching:
    def test_clustered_requests_improve_throughput(self) -> None:
        requests = [
            InferenceRequest(0.0, 600, 120),
            InferenceRequest(1.0, 650, 120),
            InferenceRequest(2.0, 700, 120),
        ]
        serial = simulate_continuous_batching(requests, max_batch_size=1)
        batched = simulate_continuous_batching(requests, max_batch_size=3)
        assert batched.throughput_tokens_per_second > serial.throughput_tokens_per_second

    def test_empty_request_list(self) -> None:
        metrics = simulate_continuous_batching([])
        assert metrics.mean_latency_ms == 0.0
        assert metrics.throughput_tokens_per_second == 0.0
