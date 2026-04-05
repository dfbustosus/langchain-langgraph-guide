"""Tests for KV-cache implementation.

Verifies correctness of the KV-cache by comparing cached outputs
against full recomputation, and tests cache operations.
"""

import numpy as np

from src.semester_1.module_01_transformers.week_1_attention.attention import (
    MultiHeadAttentionParams,
)
from src.semester_1.module_01_transformers.week_1_attention.kv_cache import (
    KVCache,
    MultiLayerKVCache,
    cached_attention_step,
    compare_cached_vs_uncached,
    estimate_kv_cache_memory,
    multi_head_cached_attention_step,
)


class TestKVCache:
    """Tests for the KVCache data structure."""

    def test_initial_state(self) -> None:
        cache = KVCache()
        assert cache.seq_len == 0
        assert cache.cached_keys is None
        assert cache.cached_values is None

    def test_append_single(self) -> None:
        cache = KVCache()
        k = np.ones((1, 1, 16))
        v = np.zeros((1, 1, 16))

        cache.append(k, v)

        assert cache.seq_len == 1
        np.testing.assert_array_equal(cache.cached_keys, k)
        np.testing.assert_array_equal(cache.cached_values, v)

    def test_append_multiple(self) -> None:
        cache = KVCache()

        for i in range(5):
            k = np.full((1, 1, 8), float(i))
            v = np.full((1, 1, 8), float(i * 10))
            cache.append(k, v)

        assert cache.seq_len == 5
        assert cache.cached_keys.shape == (1, 5, 8)
        assert cache.cached_values.shape == (1, 5, 8)

    def test_append_multi_token(self) -> None:
        """Appending multiple tokens at once (prefill)."""
        cache = KVCache()
        k = np.ones((1, 10, 16))  # 10 tokens
        v = np.zeros((1, 10, 16))

        cache.append(k, v)
        assert cache.seq_len == 10

        # Then append one more
        cache.append(np.ones((1, 1, 16)), np.zeros((1, 1, 16)))
        assert cache.seq_len == 11

    def test_reset(self) -> None:
        cache = KVCache()
        cache.append(np.ones((1, 5, 8)), np.ones((1, 5, 8)))
        assert cache.seq_len == 5

        cache.reset()
        assert cache.seq_len == 0
        assert cache.cached_keys is None


class TestMultiLayerKVCache:
    """Tests for multi-layer cache."""

    def test_create(self) -> None:
        cache = MultiLayerKVCache.create(6)
        assert len(cache.layers) == 6
        assert all(layer.seq_len == 0 for layer in cache.layers)

    def test_independent_layers(self) -> None:
        """Each layer's cache should be independent."""
        cache = MultiLayerKVCache.create(3)

        cache.layers[0].append(np.ones((1, 5, 8)), np.ones((1, 5, 8)))
        cache.layers[1].append(np.ones((1, 3, 8)), np.ones((1, 3, 8)))

        assert cache.layers[0].seq_len == 5
        assert cache.layers[1].seq_len == 3
        assert cache.layers[2].seq_len == 0

    def test_reset_all(self) -> None:
        cache = MultiLayerKVCache.create(3)
        for layer in cache.layers:
            layer.append(np.ones((1, 5, 8)), np.ones((1, 5, 8)))

        cache.reset()
        assert all(layer.seq_len == 0 for layer in cache.layers)


class TestCachedAttentionStep:
    """Tests for single-step cached attention."""

    def test_output_shape(self) -> None:
        cache = KVCache()
        q = np.random.default_rng(42).standard_normal((1, 1, 16))
        k = np.random.default_rng(42).standard_normal((1, 1, 16))
        v = np.random.default_rng(42).standard_normal((1, 1, 16))

        result = cached_attention_step(q, k, v, cache)

        assert result.output.shape == (1, 1, 16)
        assert cache.seq_len == 1

    def test_growing_context(self) -> None:
        """Each step should attend to one more token."""
        rng = np.random.default_rng(42)
        cache = KVCache()

        for step in range(5):
            q = rng.standard_normal((1, 1, 8))
            k = rng.standard_normal((1, 1, 8))
            v = rng.standard_normal((1, 1, 8))

            result = cached_attention_step(q, k, v, cache)

            assert cache.seq_len == step + 1
            assert result.weights.shape == (1, 1, step + 1)

    def test_weights_sum_to_one(self) -> None:
        rng = np.random.default_rng(42)
        cache = KVCache()

        for _ in range(5):
            q = rng.standard_normal((1, 1, 8))
            k = rng.standard_normal((1, 1, 8))
            v = rng.standard_normal((1, 1, 8))

            result = cached_attention_step(q, k, v, cache)
            row_sum = np.sum(result.weights)
            np.testing.assert_allclose(row_sum, 1.0, atol=1e-6)


class TestMultiHeadCachedAttention:
    """Tests for multi-head cached attention."""

    def test_output_shape(self) -> None:
        rng = np.random.default_rng(42)
        d_model = 32
        num_heads = 4
        params = MultiHeadAttentionParams(
            w_q=rng.standard_normal((d_model, d_model)) * 0.02,
            w_k=rng.standard_normal((d_model, d_model)) * 0.02,
            w_v=rng.standard_normal((d_model, d_model)) * 0.02,
            w_o=rng.standard_normal((d_model, d_model)) * 0.02,
        )
        cache = KVCache()
        x = rng.standard_normal((1, 1, d_model))

        result = multi_head_cached_attention_step(x, params, num_heads, cache)

        assert result.output.shape == (1, 1, d_model)

    def test_per_head_weights(self) -> None:
        rng = np.random.default_rng(42)
        d_model = 32
        num_heads = 4
        params = MultiHeadAttentionParams(
            w_q=rng.standard_normal((d_model, d_model)) * 0.02,
            w_k=rng.standard_normal((d_model, d_model)) * 0.02,
            w_v=rng.standard_normal((d_model, d_model)) * 0.02,
            w_o=rng.standard_normal((d_model, d_model)) * 0.02,
        )
        cache = KVCache()

        # Generate 5 tokens
        for _ in range(5):
            x = rng.standard_normal((1, 1, d_model))
            result = multi_head_cached_attention_step(x, params, num_heads, cache)

        # After 5 steps, last token attends to all 5 cached tokens
        assert result.head_weights.shape == (1, num_heads, 1, 5)


class TestCachedVsUncached:
    """Tests that verify cached attention is mathematically identical to full recomputation."""

    def test_outputs_match(self) -> None:
        """The core correctness test: cached must equal uncached."""
        result = compare_cached_vs_uncached(seq_len=8, d_model=32, num_heads=4)

        # Should be numerically identical (up to floating point)
        assert float(result["max_diff"]) < 1e-10

    def test_outputs_match_longer_sequence(self) -> None:
        result = compare_cached_vs_uncached(seq_len=16, d_model=64, num_heads=8)
        assert float(result["max_diff"]) < 1e-9

    def test_outputs_match_single_head(self) -> None:
        result = compare_cached_vs_uncached(seq_len=6, d_model=16, num_heads=1)
        assert float(result["max_diff"]) < 1e-10


class TestKVCacheMemoryEstimation:
    """Tests for memory estimation formulas."""

    def test_known_formula(self) -> None:
        """Verify the formula: 2 * layers * batch * seq * d * dtype_bytes."""
        mem = estimate_kv_cache_memory(
            num_layers=12,
            d_model=768,
            seq_len=2048,
            dtype_bytes=2,
            batch_size=1,
        )

        expected = 2 * 12 * 1 * 2048 * 768 * 2
        assert mem["total_bytes"] == expected

    def test_per_token_scaling(self) -> None:
        """Per-token memory should be independent of seq_len."""
        mem1 = estimate_kv_cache_memory(num_layers=12, d_model=768, seq_len=1024)
        mem2 = estimate_kv_cache_memory(num_layers=12, d_model=768, seq_len=4096)

        assert mem1["per_token_bytes"] == mem2["per_token_bytes"]

    def test_batch_size_scales_linearly(self) -> None:
        mem1 = estimate_kv_cache_memory(num_layers=12, d_model=768, seq_len=1024, batch_size=1)
        mem4 = estimate_kv_cache_memory(num_layers=12, d_model=768, seq_len=1024, batch_size=4)

        assert mem4["total_bytes"] == 4 * mem1["total_bytes"]

    def test_llama_2_70b_estimate(self) -> None:
        """Sanity check: LLaMA 2 70B KV-cache should be in the multi-GB range."""
        mem = estimate_kv_cache_memory(
            num_layers=80,
            d_model=8192,
            seq_len=4096,
            dtype_bytes=2,
            batch_size=1,
        )

        # Should be ~10 GB for the full 4096 context
        assert mem["total_gb"] > 5.0
        assert mem["total_gb"] < 20.0
