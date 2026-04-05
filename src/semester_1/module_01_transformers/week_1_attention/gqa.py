"""Grouped Query Attention (GQA) and Multi-Query Attention (MQA).

Standard multi-head attention (MHA) uses h heads for Q, K, and V, requiring
h sets of K, V projections. During inference, these K, V projections are stored
in the KV-cache, which becomes a major memory bottleneck for long sequences.

Multi-Query Attention (MQA) uses a single K, V head shared across all Q heads.
Grouped Query Attention (GQA) is the interpolation: g groups of K, V heads,
each shared across h/g query heads.

    MHA: h query heads, h key heads, h value heads  (standard)
    GQA: h query heads, g key heads, g value heads  (1 < g < h)
    MQA: h query heads, 1 key head,  1 value head   (g = 1)

Mathematical Foundation
-----------------------
For GQA with h query heads and g KV groups:

    group_size = h / g (must be integer)

    For query head i:
        group_index = i // group_size
        head_i = Attention(Q_i, K_{group_index}, V_{group_index})

    MultiHead = Concat(head_0, ..., head_{h-1}) @ W_O

The key insight: Q heads within the same group attend using the SAME K, V
projections, but each has its own Q projection. This preserves most of the
representational capacity (Q projections still differ) while dramatically
reducing KV-cache memory.

Memory savings:
    MHA KV-cache per layer: 2 * h * seq_len * d_k * dtype
    GQA KV-cache per layer: 2 * g * seq_len * d_k * dtype
    Reduction factor: g / h

    Example (LLaMA 2 70B): h=64, g=8 → 8x memory reduction
    Example (MQA): h=64, g=1 → 64x memory reduction

Quality trade-offs:
    - MQA shows slight quality degradation for complex tasks
    - GQA with g=h/8 shows negligible quality loss in practice
    - GQA is the industry standard (LLaMA 2 70B, LLaMA 3, Mistral, Gemma)

References
----------
- Shazeer, "Fast Transformer Decoding: One Write-Head is All You Need" (2019) — MQA
- Ainslie et al., "GQA: Training Generalized Multi-Query Transformer Models from
  Multi-Head Checkpoints" (2023) — GQA
"""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from src.semester_1.module_01_transformers.week_1_attention.attention import (
    scaled_dot_product_attention,
)


@dataclass(frozen=True)
class GQAParams:
    """Parameters for Grouped Query Attention.

    Q has h full heads. K, V have g groups (g <= h, h divisible by g).
    Each group of h/g query heads shares one K, V head.

    Attributes:
        w_q: Query projection. Shape: (d_model, h * d_k) = (d_model, d_model).
        w_k: Key projection. Shape: (d_model, g * d_k).
        w_v: Value projection. Shape: (d_model, g * d_k).
        w_o: Output projection. Shape: (d_model, d_model).
    """

    w_q: NDArray[np.floating]  # (d_model, d_model)
    w_k: NDArray[np.floating]  # (d_model, g * d_k)
    w_v: NDArray[np.floating]  # (d_model, g * d_k)
    w_o: NDArray[np.floating]  # (d_model, d_model)


def init_gqa_params(
    d_model: int,
    num_heads: int,
    num_kv_groups: int,
    rng: np.random.Generator | None = None,
) -> GQAParams:
    """Initialize GQA parameters.

    Args:
        d_model: Model dimensionality.
        num_heads: Number of query heads (h).
        num_kv_groups: Number of KV groups (g). Must divide num_heads.
            g=1 → MQA, g=num_heads → standard MHA.
        rng: Random generator.

    Returns:
        Initialized GQA parameters.

    Raises:
        ValueError: If num_heads is not divisible by num_kv_groups.
    """
    if num_heads % num_kv_groups != 0:
        raise ValueError(
            f"num_heads ({num_heads}) must be divisible by num_kv_groups ({num_kv_groups})"
        )

    d_k = d_model // num_heads

    if rng is None:
        rng = np.random.default_rng()

    scale_q = np.sqrt(1.0 / d_model)
    scale_kv = np.sqrt(1.0 / (num_kv_groups * d_k))

    return GQAParams(
        w_q=rng.uniform(-scale_q, scale_q, (d_model, d_model)).astype(np.float64),
        w_k=rng.uniform(-scale_kv, scale_kv, (d_model, num_kv_groups * d_k)).astype(np.float64),
        w_v=rng.uniform(-scale_kv, scale_kv, (d_model, num_kv_groups * d_k)).astype(np.float64),
        w_o=rng.uniform(-scale_q, scale_q, (d_model, d_model)).astype(np.float64),
    )


@dataclass(frozen=True)
class GQAOutput:
    """Result of Grouped Query Attention.

    Attributes:
        output: Attention output. Shape: (batch, seq_len, d_model).
        head_weights: Per-query-head attention weights.
            Shape: (batch, num_heads, seq_q, seq_k).
    """

    output: NDArray[np.floating]
    head_weights: NDArray[np.floating]


def grouped_query_attention(
    query: NDArray[np.floating],
    key: NDArray[np.floating],
    value: NDArray[np.floating],
    params: GQAParams,
    num_heads: int,
    num_kv_groups: int,
    mask: NDArray[np.floating] | None = None,
) -> GQAOutput:
    """Grouped Query Attention (Ainslie et al., 2023).

    Each KV group is shared across (num_heads // num_kv_groups) query heads.

    Implementation Strategy:
    We expand the KV heads by repeating each group to match the number of
    query heads, then proceed with standard multi-head attention. This is
    the standard approach (used in HuggingFace transformers, vLLM, etc.)
    because it maps cleanly to batched matrix operations.

    The memory savings come from the CACHE, not the computation:
    - We only store g sets of K, V in the cache (not h)
    - During attention computation, we expand g → h by repeating

    Args:
        query: Input for queries. Shape: (batch, seq_q, d_model).
        key: Input for keys. Shape: (batch, seq_k, d_model).
        value: Input for values. Shape: (batch, seq_k, d_model).
        params: GQA projection parameters.
        num_heads: Number of query heads (h).
        num_kv_groups: Number of KV groups (g).
        mask: Optional attention mask.

    Returns:
        GQAOutput with output and per-head attention weights.

    Raises:
        ValueError: If configuration is invalid.
    """
    if num_heads % num_kv_groups != 0:
        raise ValueError(
            f"num_heads ({num_heads}) must be divisible by num_kv_groups ({num_kv_groups})"
        )

    d_model = query.shape[-1]
    d_k = d_model // num_heads
    batch_size = query.shape[0]
    seq_q = query.shape[1]
    seq_k = key.shape[1]
    heads_per_group = num_heads // num_kv_groups

    # Project Q: (batch, seq, d_model) -> (batch, seq, h * d_k)
    q_proj = np.matmul(query, params.w_q)

    # Project K, V: (batch, seq, d_model) -> (batch, seq, g * d_k)
    k_proj = np.matmul(key, params.w_k)
    v_proj = np.matmul(value, params.w_v)

    # Reshape Q into heads: (batch, num_heads, seq_q, d_k)
    q_heads = q_proj.reshape(batch_size, seq_q, num_heads, d_k).transpose(0, 2, 1, 3)

    # Reshape K, V into groups: (batch, num_kv_groups, seq_k, d_k)
    k_groups = k_proj.reshape(batch_size, seq_k, num_kv_groups, d_k).transpose(0, 2, 1, 3)
    v_groups = v_proj.reshape(batch_size, seq_k, num_kv_groups, d_k).transpose(0, 2, 1, 3)

    # Expand KV groups to match query heads by repeating
    # (batch, g, seq_k, d_k) -> (batch, h, seq_k, d_k)
    # Each group is repeated heads_per_group times
    k_expanded = np.repeat(k_groups, heads_per_group, axis=1)
    v_expanded = np.repeat(v_groups, heads_per_group, axis=1)

    # Standard scaled dot-product attention per head
    attn = scaled_dot_product_attention(q_heads, k_expanded, v_expanded, mask=mask)

    # Concatenate heads: (batch, h, seq_q, d_k) -> (batch, seq_q, d_model)
    concat = attn.output.transpose(0, 2, 1, 3).reshape(batch_size, seq_q, d_model)

    # Output projection
    output = np.matmul(concat, params.w_o)

    return GQAOutput(output=output, head_weights=attn.weights)


def multi_query_attention(
    query: NDArray[np.floating],
    key: NDArray[np.floating],
    value: NDArray[np.floating],
    params: GQAParams,
    num_heads: int,
    mask: NDArray[np.floating] | None = None,
) -> GQAOutput:
    """Multi-Query Attention (Shazeer, 2019).

    Special case of GQA with num_kv_groups=1. A single K, V head is shared
    across all query heads.

    This provides the maximum KV-cache memory reduction (h-fold) at the cost
    of some quality. Original paper showed negligible quality loss on most
    benchmarks, but more sensitive tasks may benefit from GQA (g > 1).

    Args:
        query: Shape: (batch, seq_q, d_model).
        key: Shape: (batch, seq_k, d_model).
        value: Shape: (batch, seq_k, d_model).
        params: Initialized with num_kv_groups=1.
        num_heads: Number of query heads.
        mask: Optional attention mask.

    Returns:
        GQAOutput.
    """
    return grouped_query_attention(
        query,
        key,
        value,
        params,
        num_heads,
        num_kv_groups=1,
        mask=mask,
    )


def compare_attention_variants(
    d_model: int = 64,
    num_heads: int = 8,
    seq_len: int = 32,
) -> dict[str, dict[str, int]]:
    """Compare parameter counts and KV-cache sizes across MHA, GQA, and MQA.

    Demonstrates the memory trade-offs between attention variants.

    Args:
        d_model: Model dimensionality.
        num_heads: Number of query heads.
        seq_len: Sequence length for cache estimation.

    Returns:
        Dictionary of variant -> {params, kv_cache_bytes, ...}.
    """
    d_k = d_model // num_heads
    results: dict[str, dict[str, int]] = {}

    variants = [
        ("MHA (g=h)", num_heads),
        ("GQA (g=h/2)", num_heads // 2),
        ("GQA (g=h/4)", num_heads // 4),
        ("GQA (g=2)", 2),
        ("MQA (g=1)", 1),
    ]

    for name, g in variants:
        if g < 1 or num_heads % g != 0:
            continue

        # Parameter count
        q_params = d_model * d_model  # Always h heads for Q
        kv_params = 2 * d_model * (g * d_k)  # g heads for K and V
        o_params = d_model * d_model  # Output projection
        total_params = q_params + kv_params + o_params

        # KV-cache memory (fp32, 4 bytes)
        kv_cache_elements = 2 * g * d_k * seq_len  # K and V, g heads
        kv_cache_bytes = kv_cache_elements * 4  # fp32

        # For comparison: MHA cache
        mha_cache_elements = 2 * num_heads * d_k * seq_len
        mha_cache_bytes = mha_cache_elements * 4

        results[name] = {
            "num_kv_groups": g,
            "heads_per_group": num_heads // g,
            "q_params": q_params,
            "kv_params": kv_params,
            "total_params": total_params,
            "kv_cache_elements": kv_cache_elements,
            "kv_cache_bytes": kv_cache_bytes,
            "cache_reduction_vs_mha": mha_cache_bytes // kv_cache_bytes,
        }

    return results


def validate_gqa_degenerates_to_mha(
    d_model: int = 32,
    num_heads: int = 4,
    seq_len: int = 8,
) -> float:
    """Verify that GQA with g=h is mathematically identical to MHA.

    When num_kv_groups == num_heads, each KV group serves exactly one query head,
    which is standard multi-head attention.

    Returns:
        Maximum absolute difference between GQA(g=h) and MHA outputs.
    """
    from src.semester_1.module_01_transformers.week_1_attention.attention import (
        MultiHeadAttentionParams,
        multi_head_attention,
    )

    rng = np.random.default_rng(42)
    x = rng.standard_normal((1, seq_len, d_model))

    # Same weights for fair comparison
    scale = np.sqrt(1.0 / d_model)
    w_q = rng.uniform(-scale, scale, (d_model, d_model)).astype(np.float64)
    w_k = rng.uniform(-scale, scale, (d_model, d_model)).astype(np.float64)
    w_v = rng.uniform(-scale, scale, (d_model, d_model)).astype(np.float64)
    w_o = rng.uniform(-scale, scale, (d_model, d_model)).astype(np.float64)

    # GQA with g=h (should degenerate to MHA)
    gqa_params = GQAParams(w_q=w_q, w_k=w_k, w_v=w_v, w_o=w_o)
    gqa_result = grouped_query_attention(
        x,
        x,
        x,
        gqa_params,
        num_heads,
        num_kv_groups=num_heads,
    )

    # Standard MHA with identical weights
    mha_params = MultiHeadAttentionParams(w_q=w_q, w_k=w_k, w_v=w_v, w_o=w_o)
    mha_result = multi_head_attention(x, x, x, mha_params, num_heads)

    return float(np.max(np.abs(gqa_result.output - mha_result.output)))
