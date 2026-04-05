"""Inference profiling and serving-economics utilities for Week 3.

This module covers the practical systems view of inference:

- local decoding latency measurement for different sampling strategies
- first-order time-to-first-token (TTFT) and tokens/second estimates
- provider cost and latency comparisons using the Week 4 model registry
- continuous batching simulation for throughput/latency trade-off analysis

The formulas are intentionally lightweight. They are not hardware-accurate
performance models, but they preserve the correct qualitative behaviour:
larger models are slower, longer prompts increase TTFT, and continuous
bidding improves throughput when requests arrive in clusters.
"""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter
from typing import TYPE_CHECKING

import numpy as np

from src.semester_1.module_01_transformers.week_3_inference.decoding import (
    greedy_decode,
    sample_with_temperature,
    top_k_sample,
    top_p_sample,
)
from src.semester_1.module_01_transformers.week_4_apis.models import (
    ModelCategory,
    ModelInfo,
    estimate_request_cost,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    from numpy.typing import NDArray


@dataclass(frozen=True)
class DecodingLatencyBenchmark:
    """Measured local latency for one decoding strategy."""

    strategy: str
    mean_latency_ms: float
    p95_latency_ms: float
    tokens_per_second: float


@dataclass(frozen=True)
class ProviderInferenceBenchmark:
    """Estimated latency and cost for a concrete model and workload."""

    model_id: str
    provider: str
    estimated_ttft_ms: float
    estimated_tokens_per_second: float
    estimated_end_to_end_ms: float
    estimated_cost_usd: float
    estimated_cost_per_1k_output_tokens: float


@dataclass(frozen=True)
class InferenceRequest:
    """One request entering an inference server."""

    arrival_time_ms: float
    prompt_tokens: int
    output_tokens: int


@dataclass(frozen=True)
class CompletedRequest:
    """Completion timing for one served request."""

    arrival_time_ms: float
    start_time_ms: float
    finish_time_ms: float
    latency_ms: float
    prompt_tokens: int
    output_tokens: int


@dataclass(frozen=True)
class ContinuousBatchingMetrics:
    """Aggregate metrics from the continuous batching simulation."""

    completed_requests: tuple[CompletedRequest, ...]
    mean_latency_ms: float
    p95_latency_ms: float
    throughput_tokens_per_second: float
    mean_batch_size: float
    max_batch_size_observed: int


def _approximate_params_billions(model: ModelInfo) -> float:
    """Fill in missing parameter counts with category-level defaults."""
    if model.parameters_billions is not None:
        return model.parameters_billions

    defaults = {
        ModelCategory.FLAGSHIP: 200.0,
        ModelCategory.REASONING: 300.0,
        ModelCategory.STANDARD: 50.0,
        ModelCategory.SMALL: 8.0,
        ModelCategory.OPEN_SOURCE: 70.0,
    }
    return defaults[model.category]


def estimate_ttft_ms(
    model: ModelInfo,
    prompt_tokens: int,
    *,
    hardware_tflops: float = 150.0,
    utilization: float = 0.35,
    network_overhead_ms: float = 40.0,
) -> float:
    r"""Estimate time-to-first-token in milliseconds.

    Uses a first-order proxy:

    .. math::
        \mathrm{TTFT} \approx t_{net}
        + \frac{2NP + c\sqrt{N}P^2}{\eta F}

    where $N$ is model size in parameters, $P$ is prompt length, $F$ is
    hardware throughput, and $\eta$ is utilization.
    """
    params_b = _approximate_params_billions(model)
    dense_flops = 2.0 * params_b * 1e9 * prompt_tokens
    attention_flops = 4.0e6 * np.sqrt(params_b) * prompt_tokens**2
    effective_flops = hardware_tflops * utilization * 1e12
    compute_ms = (dense_flops + attention_flops) / effective_flops * 1e3
    return float(network_overhead_ms + compute_ms)


def estimate_decode_tokens_per_second(
    model: ModelInfo,
    active_context_tokens: int,
    *,
    hardware_tflops: float = 150.0,
    utilization: float = 0.35,
) -> float:
    """Estimate steady-state decode throughput.

    The decode path is approximated as linear in model size with a logarithmic
    penalty from growing KV-cache length.
    """
    params_b = _approximate_params_billions(model)
    kv_penalty = 1.0 + 0.02 * np.log2(max(active_context_tokens, 2))
    per_token_flops = 2.0 * params_b * 1e9 * kv_penalty
    effective_flops = hardware_tflops * utilization * 1e12
    return float(effective_flops / per_token_flops)


def benchmark_provider_inference(
    models: list[ModelInfo],
    prompt_tokens: int,
    output_tokens: int,
) -> list[ProviderInferenceBenchmark]:
    """Compare latency and cost across a set of models."""
    benchmarks: list[ProviderInferenceBenchmark] = []
    active_context = prompt_tokens + output_tokens

    for model in models:
        ttft_ms = estimate_ttft_ms(model, prompt_tokens)
        tokens_per_second = estimate_decode_tokens_per_second(model, active_context)
        end_to_end_ms = ttft_ms + (output_tokens / max(tokens_per_second, 1e-9)) * 1e3
        cost = estimate_request_cost(model, prompt_tokens, output_tokens)
        benchmarks.append(
            ProviderInferenceBenchmark(
                model_id=model.model_id,
                provider=model.provider.name,
                estimated_ttft_ms=ttft_ms,
                estimated_tokens_per_second=tokens_per_second,
                estimated_end_to_end_ms=end_to_end_ms,
                estimated_cost_usd=cost,
                estimated_cost_per_1k_output_tokens=(model.pricing.output_per_million / 1000.0),
            )
        )

    benchmarks.sort(key=lambda item: item.estimated_end_to_end_ms)
    return benchmarks


def benchmark_decoding_latency(
    logits: NDArray[np.floating],
    *,
    num_runs: int = 200,
    rng: np.random.Generator | None = None,
) -> list[DecodingLatencyBenchmark]:
    """Measure local decoding latency for the main sampling strategies."""
    if rng is None:
        rng = np.random.default_rng(42)

    strategies: list[tuple[str, Callable[[], object]]] = [
        ("greedy", lambda: greedy_decode(logits)),
        (
            "temperature",
            lambda: [sample_with_temperature(step, 0.8, rng) for step in logits],
        ),
        ("top-k", lambda: [top_k_sample(step, k=10, rng=rng) for step in logits]),
        ("top-p", lambda: [top_p_sample(step, p=0.9, rng=rng) for step in logits]),
    ]

    results: list[DecodingLatencyBenchmark] = []
    output_tokens = logits.shape[0]
    for name, fn in strategies:
        samples: list[float] = []
        for _ in range(num_runs):
            t0 = perf_counter()
            fn()
            samples.append((perf_counter() - t0) * 1e3)
        mean_ms = float(np.mean(samples))
        p95_ms = float(np.percentile(samples, 95))
        tokens_per_second = output_tokens / max(mean_ms / 1e3, 1e-9)
        results.append(
            DecodingLatencyBenchmark(
                strategy=name,
                mean_latency_ms=mean_ms,
                p95_latency_ms=p95_ms,
                tokens_per_second=tokens_per_second,
            )
        )
    return results


def simulate_continuous_batching(
    requests: list[InferenceRequest],
    *,
    max_batch_size: int = 4,
    batching_window_ms: float = 5.0,
    prefill_ms_per_token: float = 0.04,
    decode_ms_per_step: float = 0.8,
) -> ContinuousBatchingMetrics:
    """Simulate a continuous-batching inference server.

    Requests that arrive within the batching window are prefixed together.
    Decoding then proceeds token-by-token, allowing shorter sequences to
    complete before the rest of the batch finishes.
    """
    if not requests:
        return ContinuousBatchingMetrics((), 0.0, 0.0, 0.0, 0.0, 0)

    pending = sorted(requests, key=lambda req: req.arrival_time_ms)
    current_time = 0.0
    index = 0
    completed: list[CompletedRequest] = []
    observed_batch_sizes: list[int] = []

    while index < len(pending):
        current_time = max(current_time, pending[index].arrival_time_ms)
        batch = [pending[index]]
        index += 1

        while (
            index < len(pending)
            and len(batch) < max_batch_size
            and pending[index].arrival_time_ms <= current_time + batching_window_ms
        ):
            batch.append(pending[index])
            index += 1

        observed_batch_sizes.append(len(batch))
        batch_start = current_time
        prefill_efficiency = 1.0 - 0.25 * (len(batch) - 1) / max(max_batch_size - 1, 1)
        current_time += (
            prefill_ms_per_token * sum(req.prompt_tokens for req in batch) * prefill_efficiency
        )

        for step in range(1, max(req.output_tokens for req in batch) + 1):
            active = [req for req in batch if req.output_tokens >= step]
            current_time += decode_ms_per_step * (1.0 + 0.10 * (len(active) - 1))
            for req in active:
                if req.output_tokens == step:
                    completed.append(
                        CompletedRequest(
                            arrival_time_ms=req.arrival_time_ms,
                            start_time_ms=batch_start,
                            finish_time_ms=current_time,
                            latency_ms=current_time - req.arrival_time_ms,
                            prompt_tokens=req.prompt_tokens,
                            output_tokens=req.output_tokens,
                        )
                    )

    latencies = np.array([req.latency_ms for req in completed], dtype=np.float64)
    total_output_tokens = sum(req.output_tokens for req in requests)
    makespan_ms = max(req.finish_time_ms for req in completed) - min(
        req.arrival_time_ms for req in requests
    )
    throughput = total_output_tokens / max(makespan_ms / 1e3, 1e-9)
    return ContinuousBatchingMetrics(
        completed_requests=tuple(completed),
        mean_latency_ms=float(np.mean(latencies)),
        p95_latency_ms=float(np.percentile(latencies, 95)),
        throughput_tokens_per_second=float(throughput),
        mean_batch_size=float(np.mean(observed_batch_sizes)),
        max_batch_size_observed=max(observed_batch_sizes),
    )
