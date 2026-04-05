"""Memory and computational cost profiling for attention mechanisms.

Provides tools to measure and analyze the computational cost of attention
and Transformer operations. Designed to build intuition about:

1. The O(n^2 * d) complexity of self-attention
2. How multi-head attention distributes computation
3. Memory requirements for different model configurations
4. The parameter count formulas for Transformer models

These measurements ground the theoretical complexity analysis in concrete
numbers, which is essential for production system capacity planning.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING

import numpy as np

from src.semester_1.module_01_transformers.week_1_attention.attention import (
    init_multi_head_attention_params,
    multi_head_attention,
)
from src.semester_1.module_01_transformers.week_1_attention.transformer import (
    count_parameters,
    init_transformer_decoder_params,
    transformer_decoder,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    from matplotlib.figure import Figure


@dataclass(frozen=True)
class LatencyMeasurement:
    """Result of a latency benchmark."""

    mean_ms: float
    std_ms: float
    min_ms: float
    max_ms: float
    num_runs: int


def measure_latency(
    fn: Callable[[], object],
    num_warmup: int = 3,
    num_runs: int = 10,
) -> LatencyMeasurement:
    """Measure execution latency of a callable.

    Runs warmup iterations first (to fill caches, JIT compile if applicable),
    then measures num_runs iterations and reports statistics.

    Args:
        fn: Zero-argument callable to benchmark.
        num_warmup: Warmup iterations (not measured).
        num_runs: Measured iterations.

    Returns:
        Latency statistics in milliseconds.
    """
    # Warmup
    for _ in range(num_warmup):
        fn()

    times_ms: list[float] = []
    for _ in range(num_runs):
        start = time.perf_counter()
        fn()
        end = time.perf_counter()
        times_ms.append((end - start) * 1000)

    arr = np.array(times_ms)
    return LatencyMeasurement(
        mean_ms=float(np.mean(arr)),
        std_ms=float(np.std(arr)),
        min_ms=float(np.min(arr)),
        max_ms=float(np.max(arr)),
        num_runs=num_runs,
    )


@dataclass(frozen=True)
class AttentionComplexityProfile:
    """Complexity profile for attention at a given configuration."""

    seq_len: int
    d_model: int
    num_heads: int
    latency: LatencyMeasurement
    memory_bytes: int
    flops_estimate: int


def estimate_attention_flops(seq_len: int, d_model: int) -> int:
    """Estimate FLOPs for self-attention.

    The dominant operations in scaled dot-product attention are:
    1. Q @ K^T: O(n^2 * d_k) — n queries, each dotted with n keys of dimension d_k
    2. weights @ V: O(n^2 * d_v) — n positions, each a weighted sum of n values

    For multi-head attention with d_k = d_v = d_model / h:
    - Per head: 2 * n^2 * d_k = 2 * n^2 * (d_model / h)
    - All heads: h * 2 * n^2 * (d_model / h) = 2 * n^2 * d_model
    - Plus projections: 4 * n * d_model^2 (Q, K, V, O linear layers)

    Total: 2 * n^2 * d_model + 4 * n * d_model^2

    For large n (long sequences), the n^2 term dominates — this is why
    attention is the bottleneck for long-context models.

    Args:
        seq_len: Sequence length (n).
        d_model: Model dimensionality.

    Returns:
        Estimated number of floating-point operations.
    """
    attention_flops = 2 * seq_len * seq_len * d_model
    projection_flops = 4 * seq_len * d_model * d_model
    return attention_flops + projection_flops


def estimate_attention_memory(
    seq_len: int,
    d_model: int,
    num_heads: int,
    batch_size: int = 1,
    dtype_bytes: int = 8,
) -> int:
    """Estimate peak memory usage for self-attention.

    Key memory consumers:
    1. Q, K, V projections: 3 * batch * seq_len * d_model
    2. Attention score matrix: batch * num_heads * seq_len * seq_len
    3. Attention weights (after softmax): same as scores
    4. Output before final projection: batch * seq_len * d_model

    The score matrix is the memory bottleneck: O(n^2) per head.
    This is why FlashAttention's tiled computation (avoiding materialization
    of the full score matrix) is so impactful.

    Args:
        seq_len: Sequence length.
        d_model: Model dimensionality.
        num_heads: Number of attention heads.
        batch_size: Batch size.
        dtype_bytes: Bytes per element (8 for float64, 4 for float32).

    Returns:
        Estimated peak memory in bytes.
    """
    qkv_bytes = 3 * batch_size * seq_len * d_model * dtype_bytes
    scores_bytes = batch_size * num_heads * seq_len * seq_len * dtype_bytes
    weights_bytes = scores_bytes  # Same shape after softmax
    output_bytes = batch_size * seq_len * d_model * dtype_bytes

    return qkv_bytes + scores_bytes + weights_bytes + output_bytes


def profile_attention_scaling(
    seq_lengths: list[int] | None = None,
    d_model: int = 64,
    num_heads: int = 4,
) -> list[AttentionComplexityProfile]:
    """Profile attention across increasing sequence lengths.

    Demonstrates the O(n^2) scaling empirically: as sequence length doubles,
    latency should approximately quadruple (for the attention component).

    Args:
        seq_lengths: Sequence lengths to profile.
        d_model: Model dimensionality.
        num_heads: Number of attention heads.

    Returns:
        List of complexity profiles, one per sequence length.
    """
    if seq_lengths is None:
        seq_lengths = [16, 32, 64, 128, 256, 512]

    rng = np.random.default_rng(42)
    profiles: list[AttentionComplexityProfile] = []

    for seq_len in seq_lengths:
        x = rng.standard_normal((1, seq_len, d_model))
        params = init_multi_head_attention_params(d_model, rng)

        latency = measure_latency(
            partial(multi_head_attention, x, x, x, params, num_heads),
            num_warmup=2,
            num_runs=5,
        )

        profiles.append(
            AttentionComplexityProfile(
                seq_len=seq_len,
                d_model=d_model,
                num_heads=num_heads,
                latency=latency,
                memory_bytes=estimate_attention_memory(seq_len, d_model, num_heads),
                flops_estimate=estimate_attention_flops(seq_len, d_model),
            )
        )

    return profiles


def profile_decoder_scaling(
    num_layers_list: list[int] | None = None,
    d_model: int = 64,
    d_ff: int = 256,
    num_heads: int = 4,
    seq_len: int = 32,
) -> list[dict[str, int | float]]:
    """Profile Transformer decoder across different depths.

    Shows how parameter count and latency scale with the number of layers.
    Parameter count scales linearly with layers. Latency should also scale
    roughly linearly (assuming no memory pressure effects).

    Args:
        num_layers_list: Number of layers to profile.
        d_model: Model dimensionality.
        d_ff: Feed-forward inner dimensionality.
        num_heads: Number of attention heads.
        seq_len: Sequence length.

    Returns:
        List of profile dictionaries.
    """
    if num_layers_list is None:
        num_layers_list = [1, 2, 4, 6, 8]

    rng = np.random.default_rng(42)
    profiles: list[dict[str, int | float]] = []

    for num_layers in num_layers_list:
        x = rng.standard_normal((1, seq_len, d_model))
        params = init_transformer_decoder_params(num_layers, d_model, d_ff, rng)
        param_counts = count_parameters(params)

        latency = measure_latency(
            partial(transformer_decoder, x, params, num_heads),
            num_warmup=2,
            num_runs=5,
        )

        profiles.append(
            {
                "num_layers": num_layers,
                "total_params": param_counts["total"],
                "latency_ms": latency.mean_ms,
                "latency_std_ms": latency.std_ms,
            }
        )

    return profiles


def plot_scaling_profiles(
    profiles: list[AttentionComplexityProfile],
) -> Figure:
    """Plot attention scaling profiles: latency, memory, and FLOPs vs seq_len.

    Args:
        profiles: Output from profile_attention_scaling.

    Returns:
        Matplotlib Figure with three subplots.
    """
    import matplotlib.pyplot as plt

    seq_lens = [p.seq_len for p in profiles]
    latencies = [p.latency.mean_ms for p in profiles]
    memories_mb = [p.memory_bytes / (1024 * 1024) for p in profiles]
    flops_m = [p.flops_estimate / 1e6 for p in profiles]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    # Latency
    axes[0].plot(seq_lens, latencies, "o-", color="#3498db", linewidth=2)
    axes[0].set_xlabel("Sequence Length")
    axes[0].set_ylabel("Latency (ms)")
    axes[0].set_title("Attention Latency (O(n^2))")
    axes[0].grid(True, alpha=0.3)

    # Memory
    axes[1].plot(seq_lens, memories_mb, "s-", color="#e74c3c", linewidth=2)
    axes[1].set_xlabel("Sequence Length")
    axes[1].set_ylabel("Memory (MB)")
    axes[1].set_title("Peak Memory Usage")
    axes[1].grid(True, alpha=0.3)

    # FLOPs
    axes[2].plot(seq_lens, flops_m, "^-", color="#2ecc71", linewidth=2)
    axes[2].set_xlabel("Sequence Length")
    axes[2].set_ylabel("FLOPs (millions)")
    axes[2].set_title("Estimated FLOPs")
    axes[2].grid(True, alpha=0.3)

    fig.suptitle("Self-Attention Scaling Analysis", fontsize=13)
    fig.tight_layout()

    return fig
