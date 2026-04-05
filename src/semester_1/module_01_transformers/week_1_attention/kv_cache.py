"""KV-cache for efficient autoregressive inference.

During autoregressive generation, the model generates one token at a time.
Without a KV-cache, at step t the model must recompute attention over all t
previous tokens — O(t^2) total work across the full sequence. With a KV-cache,
we store the K and V projections from previous steps and only compute the new
token's Q, K, V — reducing each step to O(t) and total generation to O(n^2/2).

Mathematical Foundation
-----------------------
At generation step t, with input x_t:

    Without cache (naive):
        Q = [x_1, ..., x_t] @ W_Q     # (t, d_model)
        K = [x_1, ..., x_t] @ W_K     # (t, d_model)
        V = [x_1, ..., x_t] @ W_V     # (t, d_model)
        output = Attention(Q, K, V)     # Full recomputation

    With cache (efficient):
        k_new = x_t @ W_K              # (1, d_model) — just this step
        v_new = x_t @ W_V              # (1, d_model) — just this step
        K = concat(K_cached, k_new)    # Append to cache
        V = concat(V_cached, v_new)    # Append to cache
        q_t = x_t @ W_Q               # (1, d_model) — only current query
        output_t = Attention(q_t, K, V) # Attend over full K, V

    The outputs are IDENTICAL — the cache is an optimization, not an
    approximation. This is because attention over [x_1...x_t] with causal
    masking only uses K, V from positions <= t, which are unchanged from
    previous steps.

Memory Analysis
--------------
KV-cache memory per layer = 2 * seq_len * d_model * sizeof(dtype)
For a 70B model (80 layers, d_model=8192, fp16):
    Per token per layer: 2 * 8192 * 2 bytes = 32 KB
    Per token total: 32 KB * 80 layers = 2.5 MB
    For 4096 tokens: ~10 GB of KV-cache alone

This is why KV-cache memory is often the bottleneck for long sequences
and why techniques like GQA, MQA, and PagedAttention are critical.

References
----------
- Pope et al., "Efficiently Scaling Transformer Inference" (2022)
- Kwon et al., "Efficient Memory Management for Large Language Model Serving
  with PagedAttention" (2023)
"""

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from src.semester_1.module_01_transformers.week_1_attention.attention import (
    AttentionOutput,
    MultiHeadAttentionOutput,
    MultiHeadAttentionParams,
    scaled_dot_product_attention,
)


@dataclass
class KVCache:
    """Key-Value cache for a single attention layer.

    Stores the projected K and V tensors from all previous generation steps.
    During generation step t, the cache contains K and V for positions 0..t-1.

    The cache grows dynamically as tokens are generated. In production systems,
    the cache is typically pre-allocated to max_seq_len to avoid repeated
    memory allocation.

    Attributes:
        cached_keys: Accumulated key projections. Shape: (batch, steps_so_far, d_model)
            or None if cache is empty.
        cached_values: Accumulated value projections. Shape: (batch, steps_so_far, d_model)
            or None if cache is empty.
    """

    cached_keys: NDArray[np.floating] | None = field(default=None)
    cached_values: NDArray[np.floating] | None = field(default=None)

    @property
    def seq_len(self) -> int:
        """Number of tokens currently in the cache."""
        if self.cached_keys is None:
            return 0
        return int(self.cached_keys.shape[1])

    def append(
        self,
        new_keys: NDArray[np.floating],
        new_values: NDArray[np.floating],
    ) -> None:
        """Append new K, V entries to the cache.

        Args:
            new_keys: New key projections. Shape: (batch, new_tokens, d_model).
            new_values: New value projections. Shape: (batch, new_tokens, d_model).
        """
        if self.cached_keys is None:
            self.cached_keys = new_keys
            self.cached_values = new_values
        else:
            self.cached_keys = np.concatenate([self.cached_keys, new_keys], axis=1)
            self.cached_values = np.concatenate([self.cached_values, new_values], axis=1)

    def reset(self) -> None:
        """Clear the cache for a new generation sequence."""
        self.cached_keys = None
        self.cached_values = None


@dataclass
class MultiLayerKVCache:
    """KV-cache for all layers in a Transformer decoder.

    Each layer has its own independent KV-cache because the K, V projections
    differ per layer (different W_K, W_V weights produce different representations).
    """

    layers: list[KVCache] = field(default_factory=list)

    @classmethod
    def create(cls, num_layers: int) -> "MultiLayerKVCache":
        """Create an empty cache for all layers."""
        return cls(layers=[KVCache() for _ in range(num_layers)])

    def reset(self) -> None:
        """Clear all layer caches."""
        for layer_cache in self.layers:
            layer_cache.reset()


def cached_attention_step(
    query: NDArray[np.floating],
    key: NDArray[np.floating],
    value: NDArray[np.floating],
    cache: KVCache,
) -> AttentionOutput:
    """Single-step attention with KV-cache.

    This is the core operation during autoregressive generation:
    1. Append the new K, V to the cache
    2. Compute attention using the current Q against ALL cached K, V
    3. Return the attention output for the current position(s)

    The result is mathematically identical to running full attention over
    the entire sequence from scratch, but much more efficient since we
    avoid recomputing K, V for previous positions.

    Complexity without cache: O(t^2 * d) per step, O(t^3 * d) total
    Complexity with cache: O(t * d) per step, O(t^2 * d) total
    Savings: O(t) factor reduction in total compute

    Args:
        query: Current step's query. Shape: (batch, 1, d_k) for single-token generation.
        key: Current step's key projection. Shape: (batch, 1, d_k).
        value: Current step's value projection. Shape: (batch, 1, d_v).
        cache: KV-cache to update and read from.

    Returns:
        AttentionOutput for the current position(s).
        Weights shape: (batch, num_new_tokens, total_cached_tokens).
    """
    # Append new K, V to cache
    cache.append(key, value)

    # Attend current Q over all cached K, V
    # No mask needed — causal property is enforced by the sequential generation
    # (we only ever see past tokens in the cache)
    assert cache.cached_keys is not None
    assert cache.cached_values is not None
    return scaled_dot_product_attention(
        query=query,
        key=cache.cached_keys,
        value=cache.cached_values,
    )


def multi_head_cached_attention_step(
    x: NDArray[np.floating],
    params: MultiHeadAttentionParams,
    num_heads: int,
    cache: KVCache,
) -> MultiHeadAttentionOutput:
    """Multi-head attention step with KV-cache.

    Full pipeline for one generation step:
    1. Project input to Q, K, V
    2. Append K, V to cache
    3. Compute multi-head attention with Q against all cached K, V
    4. Return output

    Args:
        x: Current token representation. Shape: (batch, 1, d_model).
        params: Attention projection parameters.
        num_heads: Number of attention heads.
        cache: Per-layer KV-cache.

    Returns:
        MultiHeadAttentionOutput for the current token.
    """
    d_model = x.shape[-1]
    d_k = d_model // num_heads
    batch_size = x.shape[0]
    new_tokens = x.shape[1]

    # Project current step
    q = np.matmul(x, params.w_q)
    k_new = np.matmul(x, params.w_k)
    v_new = np.matmul(x, params.w_v)

    # Append to cache (in full d_model space, before head splitting)
    cache.append(k_new, v_new)
    assert cache.cached_keys is not None
    assert cache.cached_values is not None

    # Reshape all cached K, V into heads
    total_len = cache.seq_len
    k_all = cache.cached_keys.reshape(batch_size, total_len, num_heads, d_k).transpose(0, 2, 1, 3)
    v_all = cache.cached_values.reshape(batch_size, total_len, num_heads, d_k).transpose(
        0, 2, 1, 3
    )

    # Reshape Q into heads
    q_heads = q.reshape(batch_size, new_tokens, num_heads, d_k).transpose(0, 2, 1, 3)

    # Attention: Q(1 token) x K(all cached tokens)
    attn = scaled_dot_product_attention(q_heads, k_all, v_all)

    # Concatenate heads and project
    concat = attn.output.transpose(0, 2, 1, 3).reshape(batch_size, new_tokens, d_model)
    output = np.matmul(concat, params.w_o)

    return MultiHeadAttentionOutput(output=output, head_weights=attn.weights)


def generate_with_cache(
    prompt_embeddings: NDArray[np.floating],
    params: MultiHeadAttentionParams,
    num_heads: int,
    num_steps: int,
) -> tuple[list[NDArray[np.floating]], list[NDArray[np.floating]]]:
    """Demonstrate autoregressive generation with KV-cache.

    Simulates token-by-token generation to show how the cache works:
    1. Process prompt (prefill): compute K, V for all prompt tokens at once
    2. Generate tokens one at a time, using the cache

    This is a simplified demonstration — a real model would apply the full
    decoder stack, sample from logits, and embed the sampled token.

    Args:
        prompt_embeddings: Prompt token representations. Shape: (1, prompt_len, d_model).
        params: Attention parameters.
        num_heads: Number of heads.
        num_steps: Number of tokens to generate.

    Returns:
        Tuple of (outputs, attention_weights) for each generation step.
        outputs: List of length num_steps, each shape (1, 1, d_model).
        attention_weights: List of weight matrices showing how each step
            attends to the growing context.
    """
    cache = KVCache()
    rng = np.random.default_rng(42)
    d_model = prompt_embeddings.shape[-1]

    # Prefill: process entire prompt at once
    k_prompt = np.matmul(prompt_embeddings, params.w_k)
    v_prompt = np.matmul(prompt_embeddings, params.w_v)
    cache.append(k_prompt, v_prompt)

    # Get the last prompt position's output as the starting point
    outputs: list[NDArray[np.floating]] = []
    attention_weights: list[NDArray[np.floating]] = []

    # Simulated current token representation
    current = prompt_embeddings[:, -1:, :]  # Start from last prompt token

    for _ in range(num_steps):
        result = multi_head_cached_attention_step(current, params, num_heads, cache)
        outputs.append(result.output)
        attention_weights.append(result.head_weights)

        # In a real model: output -> logits -> sample -> embed -> next input
        # Here we simulate with random embeddings
        current = rng.standard_normal((1, 1, d_model))

    return outputs, attention_weights


def compare_cached_vs_uncached(
    seq_len: int,
    d_model: int,
    num_heads: int,
) -> dict[str, NDArray[np.floating]]:
    """Verify that cached and uncached attention produce identical results.

    This is the correctness proof for KV-caching: the optimization must not
    change the output. We generate a sequence step-by-step using the cache,
    then compare against full recomputation.

    Args:
        seq_len: Total sequence length to verify.
        d_model: Model dimensionality.
        num_heads: Number of attention heads.

    Returns:
        Dictionary with:
            - 'max_diff': Maximum absolute difference between cached and uncached outputs
            - 'cached_outputs': Outputs from cached generation
            - 'uncached_outputs': Outputs from full recomputation
    """
    rng = np.random.default_rng(42)
    params = MultiHeadAttentionParams(
        w_q=rng.standard_normal((d_model, d_model)).astype(np.float64) * 0.02,
        w_k=rng.standard_normal((d_model, d_model)).astype(np.float64) * 0.02,
        w_v=rng.standard_normal((d_model, d_model)).astype(np.float64) * 0.02,
        w_o=rng.standard_normal((d_model, d_model)).astype(np.float64) * 0.02,
    )

    # Generate random token embeddings
    tokens = rng.standard_normal((1, seq_len, d_model))

    # Method 1: Step-by-step with cache
    cache = KVCache()
    cached_outputs = []
    for t in range(seq_len):
        token_t = tokens[:, t : t + 1, :]
        result = multi_head_cached_attention_step(token_t, params, num_heads, cache)
        cached_outputs.append(result.output[0, 0])

    cached_stack = np.stack(cached_outputs)

    # Method 2: Full computation with causal mask (for comparison)
    from src.semester_1.module_01_transformers.week_1_attention.attention import (
        create_causal_mask,
        multi_head_attention,
    )

    full_result = multi_head_attention(
        query=tokens,
        key=tokens,
        value=tokens,
        params=params,
        num_heads=num_heads,
        mask=create_causal_mask(seq_len),
    )
    uncached_stack = full_result.output[0]

    return {
        "max_diff": np.array(np.max(np.abs(cached_stack - uncached_stack))),
        "cached_outputs": cached_stack,
        "uncached_outputs": uncached_stack,
    }


def estimate_kv_cache_memory(
    num_layers: int,
    d_model: int,
    seq_len: int,
    dtype_bytes: int = 2,
    batch_size: int = 1,
) -> dict[str, float]:
    """Estimate KV-cache memory requirements.

    For each layer, the cache stores:
        K: (batch, seq_len, d_model) and V: (batch, seq_len, d_model)

    Total bytes = 2 * num_layers * batch_size * seq_len * d_model * dtype_bytes

    Args:
        num_layers: Number of Transformer layers.
        d_model: Model dimensionality.
        seq_len: Maximum sequence length.
        dtype_bytes: Bytes per element (2 for fp16, 4 for fp32).
        batch_size: Batch size.

    Returns:
        Dictionary with memory estimates in bytes, MB, and GB.
    """
    total_bytes = 2 * num_layers * batch_size * seq_len * d_model * dtype_bytes
    per_token_bytes = 2 * num_layers * d_model * dtype_bytes
    per_layer_bytes = 2 * batch_size * seq_len * d_model * dtype_bytes

    return {
        "total_bytes": float(total_bytes),
        "total_mb": total_bytes / (1024**2),
        "total_gb": total_bytes / (1024**3),
        "per_token_bytes": float(per_token_bytes),
        "per_token_kb": per_token_bytes / 1024,
        "per_layer_mb": per_layer_bytes / (1024**2),
    }
