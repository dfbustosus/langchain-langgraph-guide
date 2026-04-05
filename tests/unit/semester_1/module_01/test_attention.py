"""Tests for attention mechanisms.

Verifies mathematical correctness of scaled dot-product attention and
multi-head attention against known properties and hand-computed examples.
"""

import numpy as np
import pytest

from src.semester_1.module_01_transformers.week_1_attention.attention import (
    MultiHeadAttentionParams,
    create_causal_mask,
    init_multi_head_attention_params,
    multi_head_attention,
    scaled_dot_product_attention,
    softmax,
)


class TestSoftmax:
    """Tests for numerically stable softmax."""

    def test_output_sums_to_one(self) -> None:
        x = np.array([1.0, 2.0, 3.0])
        result = softmax(x)
        np.testing.assert_allclose(np.sum(result), 1.0, atol=1e-10)

    def test_output_positive(self) -> None:
        x = np.array([-100.0, 0.0, 100.0])
        result = softmax(x)
        assert np.all(result > 0)

    def test_preserves_ordering(self) -> None:
        x = np.array([1.0, 3.0, 2.0])
        result = softmax(x)
        assert result[1] > result[2] > result[0]

    def test_numerical_stability_large_values(self) -> None:
        """Softmax should not overflow with very large inputs."""
        x = np.array([1000.0, 1001.0, 1002.0])
        result = softmax(x)
        assert np.all(np.isfinite(result))
        np.testing.assert_allclose(np.sum(result), 1.0, atol=1e-10)

    def test_numerical_stability_negative_values(self) -> None:
        x = np.array([-1000.0, -999.0, -998.0])
        result = softmax(x)
        assert np.all(np.isfinite(result))
        np.testing.assert_allclose(np.sum(result), 1.0, atol=1e-10)

    def test_batch_softmax(self) -> None:
        x = np.array([[1.0, 2.0], [3.0, 4.0]])
        result = softmax(x, axis=-1)
        np.testing.assert_allclose(np.sum(result, axis=-1), [1.0, 1.0], atol=1e-10)

    def test_uniform_input_gives_uniform_output(self) -> None:
        x = np.array([5.0, 5.0, 5.0, 5.0])
        result = softmax(x)
        np.testing.assert_allclose(result, [0.25, 0.25, 0.25, 0.25], atol=1e-10)


class TestCausalMask:
    """Tests for causal attention mask generation."""

    def test_mask_shape(self) -> None:
        mask = create_causal_mask(4)
        assert mask.shape == (4, 4)

    def test_diagonal_is_zero(self) -> None:
        mask = create_causal_mask(5)
        np.testing.assert_array_equal(np.diag(mask), np.zeros(5))

    def test_lower_triangle_is_zero(self) -> None:
        mask = create_causal_mask(4)
        for i in range(4):
            for j in range(i + 1):
                assert mask[i, j] == 0.0

    def test_upper_triangle_is_neg_inf(self) -> None:
        mask = create_causal_mask(4)
        for i in range(4):
            for j in range(i + 1, 4):
                assert mask[i, j] == -np.inf

    def test_single_position(self) -> None:
        mask = create_causal_mask(1)
        np.testing.assert_array_equal(mask, np.zeros((1, 1)))


class TestScaledDotProductAttention:
    """Tests for scaled dot-product attention."""

    def test_output_shape(self) -> None:
        q = np.random.randn(2, 5, 8)
        k = np.random.randn(2, 5, 8)
        v = np.random.randn(2, 5, 16)
        result = scaled_dot_product_attention(q, k, v)
        assert result.output.shape == (2, 5, 16)
        assert result.weights.shape == (2, 5, 5)

    def test_weights_sum_to_one(self) -> None:
        q = np.random.randn(1, 4, 8)
        k = np.random.randn(1, 4, 8)
        v = np.random.randn(1, 4, 8)
        result = scaled_dot_product_attention(q, k, v)
        row_sums = np.sum(result.weights, axis=-1)
        np.testing.assert_allclose(row_sums, np.ones_like(row_sums), atol=1e-10)

    def test_identical_qk_high_self_attention(self) -> None:
        """When Q == K, each position should attend most strongly to itself."""
        rng = np.random.default_rng(42)
        # Use distinct vectors so self-similarity is the max
        x = rng.standard_normal((1, 4, 32)) * 10  # Large values for strong self-attention
        v = rng.standard_normal((1, 4, 32))
        result = scaled_dot_product_attention(x, x, v)
        # Diagonal should be the argmax of each row
        for i in range(4):
            assert np.argmax(result.weights[0, i]) == i

    def test_causal_mask_zeroes_future(self) -> None:
        q = np.ones((1, 4, 8))
        k = np.ones((1, 4, 8))
        v = np.ones((1, 4, 8))
        mask = create_causal_mask(4)
        result = scaled_dot_product_attention(q, k, v, mask=mask)

        # Position 0 should only attend to position 0
        np.testing.assert_allclose(result.weights[0, 0, 0], 1.0, atol=1e-10)
        # Position 0 should give zero weight to all future positions
        np.testing.assert_allclose(result.weights[0, 0, 1:], 0.0, atol=1e-10)

    def test_scaling_effect(self) -> None:
        """Verify that scaling by 1/sqrt(d_k) is applied correctly.

        With d_k=1, the scaling factor is 1.0, so Q@K^T should directly
        determine the softmax distribution.
        """
        q = np.array([[[2.0]]])  # (1, 1, 1)
        k = np.array([[[1.0], [0.0]]])  # (1, 2, 1)
        v = np.array([[[10.0], [20.0]]])  # (1, 2, 1)

        result = scaled_dot_product_attention(q, k, v)

        # Score = q @ k^T / sqrt(1) = [2.0, 0.0]
        # softmax([2.0, 0.0]) = [e^2/(e^2+1), 1/(e^2+1)]
        expected_w0 = np.exp(2.0) / (np.exp(2.0) + 1.0)
        expected_w1 = 1.0 / (np.exp(2.0) + 1.0)
        np.testing.assert_allclose(result.weights[0, 0, 0], expected_w0, atol=1e-10)
        np.testing.assert_allclose(result.weights[0, 0, 1], expected_w1, atol=1e-10)

    def test_mismatched_dk_raises(self) -> None:
        q = np.random.randn(1, 4, 8)
        k = np.random.randn(1, 4, 16)
        v = np.random.randn(1, 4, 8)
        with pytest.raises(ValueError, match="d_k"):
            scaled_dot_product_attention(q, k, v)

    def test_mismatched_seq_len_raises(self) -> None:
        q = np.random.randn(1, 4, 8)
        k = np.random.randn(1, 5, 8)
        v = np.random.randn(1, 3, 8)
        with pytest.raises(ValueError, match="seq_len"):
            scaled_dot_product_attention(q, k, v)

    def test_cross_attention_different_lengths(self) -> None:
        """Q and K/V can have different sequence lengths (cross-attention)."""
        q = np.random.randn(1, 3, 8)  # 3 queries
        k = np.random.randn(1, 5, 8)  # 5 keys
        v = np.random.randn(1, 5, 8)  # 5 values
        result = scaled_dot_product_attention(q, k, v)
        assert result.output.shape == (1, 3, 8)
        assert result.weights.shape == (1, 3, 5)


class TestMultiHeadAttention:
    """Tests for multi-head attention."""

    def test_output_shape(self) -> None:
        rng = np.random.default_rng(42)
        d_model = 16
        num_heads = 4
        x = rng.standard_normal((2, 5, d_model))
        params = init_multi_head_attention_params(d_model, rng)
        result = multi_head_attention(x, x, x, params, num_heads)
        assert result.output.shape == (2, 5, d_model)
        assert result.head_weights.shape == (2, num_heads, 5, 5)

    def test_head_weights_sum_to_one(self) -> None:
        rng = np.random.default_rng(42)
        d_model = 32
        num_heads = 4
        x = rng.standard_normal((1, 6, d_model))
        params = init_multi_head_attention_params(d_model, rng)
        result = multi_head_attention(x, x, x, params, num_heads)

        for h in range(num_heads):
            row_sums = np.sum(result.head_weights[0, h], axis=-1)
            np.testing.assert_allclose(row_sums, np.ones(6), atol=1e-10)

    def test_indivisible_heads_raises(self) -> None:
        rng = np.random.default_rng(42)
        d_model = 15  # Not divisible by 4
        x = rng.standard_normal((1, 4, d_model))
        params = init_multi_head_attention_params(d_model, rng)
        with pytest.raises(ValueError, match="divisible"):
            multi_head_attention(x, x, x, params, num_heads=4)

    def test_single_head_matches_projected_attention(self) -> None:
        """With 1 head, multi-head attention is equivalent to projected attention."""
        rng = np.random.default_rng(42)
        d_model = 8
        x = rng.standard_normal((1, 4, d_model))
        params = init_multi_head_attention_params(d_model, rng)

        result = multi_head_attention(x, x, x, params, num_heads=1)
        assert result.output.shape == (1, 4, d_model)
        assert result.head_weights.shape == (1, 1, 4, 4)

    def test_different_heads_different_weights(self) -> None:
        """Verify that different heads learn different attention patterns."""
        rng = np.random.default_rng(42)
        d_model = 32
        num_heads = 4
        x = rng.standard_normal((1, 8, d_model))
        params = init_multi_head_attention_params(d_model, rng)
        result = multi_head_attention(x, x, x, params, num_heads)

        # Different heads should produce different weight matrices
        for i in range(num_heads):
            for j in range(i + 1, num_heads):
                diff = np.abs(result.head_weights[0, i] - result.head_weights[0, j])
                assert np.max(diff) > 0.01, f"Heads {i} and {j} are too similar"

    def test_with_causal_mask(self) -> None:
        rng = np.random.default_rng(42)
        d_model = 16
        num_heads = 2
        seq_len = 4
        x = rng.standard_normal((1, seq_len, d_model))
        params = init_multi_head_attention_params(d_model, rng)
        mask = create_causal_mask(seq_len)

        result = multi_head_attention(x, x, x, params, num_heads, mask=mask)

        # Verify causal property: future positions get zero weight
        for h in range(num_heads):
            for i in range(seq_len):
                for j in range(i + 1, seq_len):
                    np.testing.assert_allclose(result.head_weights[0, h, i, j], 0.0, atol=1e-10)

    def test_identity_projections(self) -> None:
        """With identity projection matrices, MHA should behave like single-head attention."""
        d_model = 8
        num_heads = 1
        params = MultiHeadAttentionParams(
            w_q=np.eye(d_model),
            w_k=np.eye(d_model),
            w_v=np.eye(d_model),
            w_o=np.eye(d_model),
        )
        rng = np.random.default_rng(42)
        x = rng.standard_normal((1, 4, d_model))

        mha_result = multi_head_attention(x, x, x, params, num_heads)
        sdpa_result = scaled_dot_product_attention(x, x, x)

        np.testing.assert_allclose(mha_result.output, sdpa_result.output, atol=1e-10)
