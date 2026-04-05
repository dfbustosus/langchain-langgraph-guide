"""Tests for the minimal Transformer decoder.

Verifies layer norm, feed-forward network, decoder block, and full decoder
stack against known mathematical properties and expected behaviors.
"""

import numpy as np

from src.semester_1.module_01_transformers.week_1_attention.transformer import (
    count_parameters,
    decoder_block,
    feed_forward,
    init_decoder_block_params,
    init_transformer_decoder_params,
    layer_norm,
    transformer_decoder,
)


class TestLayerNorm:
    """Tests for layer normalization."""

    def test_output_zero_mean(self) -> None:
        """After normalization, the last dimension should have zero mean."""
        x = np.array([[1.0, 2.0, 3.0, 4.0]])
        gamma = np.ones(4)
        beta = np.zeros(4)
        result = layer_norm(x, gamma, beta)
        np.testing.assert_allclose(np.mean(result, axis=-1), 0.0, atol=1e-10)

    def test_output_unit_variance(self) -> None:
        """After normalization (gamma=1, beta=0), variance should be ~1."""
        rng = np.random.default_rng(42)
        x = rng.standard_normal((4, 64))
        gamma = np.ones(64)
        beta = np.zeros(64)
        result = layer_norm(x, gamma, beta)
        variances = np.var(result, axis=-1)
        np.testing.assert_allclose(variances, 1.0, atol=1e-3)

    def test_gamma_scales_output(self) -> None:
        x = np.array([[0.0, 1.0, 2.0, 3.0]])
        gamma = np.full(4, 2.0)
        beta = np.zeros(4)
        result = layer_norm(x, gamma, beta)
        # Variance should be gamma^2 = 4.0
        np.testing.assert_allclose(np.var(result, axis=-1), 4.0, atol=1e-3)

    def test_beta_shifts_output(self) -> None:
        x = np.array([[0.0, 1.0, 2.0, 3.0]])
        gamma = np.ones(4)
        beta = np.full(4, 5.0)
        result = layer_norm(x, gamma, beta)
        np.testing.assert_allclose(np.mean(result, axis=-1), 5.0, atol=1e-5)

    def test_batch_independence(self) -> None:
        """Each sample in the batch should be normalized independently."""
        x = np.array(
            [
                [1.0, 2.0, 3.0],
                [100.0, 200.0, 300.0],
            ]
        )
        gamma = np.ones(3)
        beta = np.zeros(3)
        result = layer_norm(x, gamma, beta)
        # Both rows should have the same normalized values (just scaled versions)
        np.testing.assert_allclose(result[0], result[1], atol=1e-4)

    def test_3d_input(self) -> None:
        """Should work with (batch, seq_len, d_model) shaped input."""
        rng = np.random.default_rng(42)
        x = rng.standard_normal((2, 5, 16))
        gamma = np.ones(16)
        beta = np.zeros(16)
        result = layer_norm(x, gamma, beta)
        assert result.shape == (2, 5, 16)
        means = np.mean(result, axis=-1)
        np.testing.assert_allclose(means, 0.0, atol=1e-10)


class TestFeedForward:
    """Tests for position-wise feed-forward network."""

    def test_output_shape(self) -> None:
        x = np.random.randn(2, 5, 8)
        w1 = np.random.randn(8, 32)
        b1 = np.zeros(32)
        w2 = np.random.randn(32, 8)
        b2 = np.zeros(8)
        result = feed_forward(x, w1, b1, w2, b2)
        assert result.shape == (2, 5, 8)

    def test_relu_kills_negatives(self) -> None:
        """Verify ReLU activation: negative hidden values should be zero."""
        x = np.ones((1, 1, 4))
        # Weights that produce negative hidden values
        w1 = -np.ones((4, 4))
        b1 = np.zeros(4)
        w2 = np.ones((4, 4))
        b2 = np.zeros(4)
        result = feed_forward(x, w1, b1, w2, b2)
        # x @ w1 = [-4, -4, -4, -4], ReLU -> [0, 0, 0, 0], output = [0, 0, 0, 0]
        np.testing.assert_allclose(result, 0.0, atol=1e-10)

    def test_position_independence(self) -> None:
        """FFN is applied identically at each position (position-wise)."""
        rng = np.random.default_rng(42)
        d_model = 8
        d_ff = 32
        w1 = rng.standard_normal((d_model, d_ff))
        b1 = np.zeros(d_ff)
        w2 = rng.standard_normal((d_ff, d_model))
        b2 = np.zeros(d_model)

        single_pos = rng.standard_normal((1, 1, d_model))
        result_single = feed_forward(single_pos, w1, b1, w2, b2)

        # Same vector at 3 positions should produce the same output at each
        x = np.broadcast_to(single_pos, (1, 3, d_model)).copy()
        result_multi = feed_forward(x, w1, b1, w2, b2)

        for pos in range(3):
            np.testing.assert_allclose(result_multi[0, pos], result_single[0, 0], atol=1e-10)


class TestDecoderBlock:
    """Tests for the Transformer decoder block."""

    def test_output_shape(self) -> None:
        rng = np.random.default_rng(42)
        d_model = 16
        params = init_decoder_block_params(d_model, d_ff=64, rng=rng)
        x = rng.standard_normal((2, 5, d_model))
        result = decoder_block(x, params, num_heads=4)
        assert result.output.shape == (2, 5, d_model)
        assert result.attn_output.head_weights.shape == (2, 4, 5, 5)

    def test_residual_connection(self) -> None:
        """Output should not be too far from input due to residual connections.

        With random initialization and zero biases (gamma=1, beta=0 in LN),
        the residual connection ensures output ≈ input + small perturbation.
        """
        rng = np.random.default_rng(42)
        d_model = 16
        params = init_decoder_block_params(d_model, d_ff=64, rng=rng)
        x = rng.standard_normal((1, 4, d_model))
        result = decoder_block(x, params, num_heads=4)

        # The output should be correlated with the input (residual preserves signal)
        correlation = np.corrcoef(x.flatten(), result.output.flatten())[0, 1]
        assert correlation > 0.1, "Residual connection should preserve some input signal"

    def test_causal_masking(self) -> None:
        """With causal mask, attention weights should be lower-triangular."""
        from src.semester_1.module_01_transformers.week_1_attention.attention import (
            create_causal_mask,
        )

        rng = np.random.default_rng(42)
        d_model = 16
        seq_len = 4
        params = init_decoder_block_params(d_model, d_ff=64, rng=rng)
        x = rng.standard_normal((1, seq_len, d_model))
        mask = create_causal_mask(seq_len)
        result = decoder_block(x, params, num_heads=2, mask=mask)

        # All upper-triangular attention weights should be zero
        for h in range(2):
            for i in range(seq_len):
                for j in range(i + 1, seq_len):
                    np.testing.assert_allclose(
                        result.attn_output.head_weights[0, h, i, j], 0.0, atol=1e-10
                    )


class TestTransformerDecoder:
    """Tests for the full Transformer decoder stack."""

    def test_output_shape(self) -> None:
        rng = np.random.default_rng(42)
        d_model = 16
        params = init_transformer_decoder_params(num_layers=3, d_model=d_model, d_ff=64, rng=rng)
        x = rng.standard_normal((2, 5, d_model))
        result = transformer_decoder(x, params, num_heads=4)
        assert result.output.shape == (2, 5, d_model)
        assert len(result.layer_attention_weights) == 3

    def test_layer_count(self) -> None:
        rng = np.random.default_rng(42)
        params = init_transformer_decoder_params(num_layers=6, d_model=32, d_ff=128, rng=rng)
        x = rng.standard_normal((1, 4, 32))
        result = transformer_decoder(x, params, num_heads=4)
        assert len(result.layer_attention_weights) == 6

    def test_causal_masking_all_layers(self) -> None:
        """Causal masking should be applied at every layer."""
        rng = np.random.default_rng(42)
        d_model = 16
        num_heads = 2
        seq_len = 4
        params = init_transformer_decoder_params(num_layers=3, d_model=d_model, d_ff=64, rng=rng)
        x = rng.standard_normal((1, seq_len, d_model))
        result = transformer_decoder(x, params, num_heads)

        for layer_idx, weights in enumerate(result.layer_attention_weights):
            for h in range(num_heads):
                for i in range(seq_len):
                    for j in range(i + 1, seq_len):
                        np.testing.assert_allclose(
                            weights[0, h, i, j],
                            0.0,
                            atol=1e-10,
                            err_msg=f"Layer {layer_idx}, head {h}, pos ({i},{j})",
                        )

    def test_single_layer_matches_block(self) -> None:
        """A 1-layer decoder should match a single decoder block + final LN."""
        rng = np.random.default_rng(42)
        d_model = 16
        num_heads = 2
        params = init_transformer_decoder_params(num_layers=1, d_model=d_model, d_ff=64, rng=rng)
        x = rng.standard_normal((1, 4, d_model))
        result = transformer_decoder(x, params, num_heads)

        # Manual computation: one block + final LN
        from src.semester_1.module_01_transformers.week_1_attention.attention import (
            create_causal_mask,
        )

        mask = create_causal_mask(4)
        block_out = decoder_block(x, params.layers[0], num_heads, mask=mask)
        expected = layer_norm(block_out.output, params.final_ln_gamma, params.final_ln_beta)

        np.testing.assert_allclose(result.output, expected, atol=1e-10)


class TestCountParameters:
    """Tests for parameter counting."""

    def test_single_layer_count(self) -> None:
        """Verify parameter count formula for a single-layer decoder.

        For d_model=8, d_ff=32:
        - LN1: 8 (gamma) + 8 (beta) = 16
        - Attention: 4 * (8 * 8) = 256 (W_Q, W_K, W_V, W_O)
        - LN2: 16
        - FFN: (8 * 32) + 32 + (32 * 8) + 8 = 256 + 32 + 256 + 8 = 552
        - Final LN: 16
        - Total: 16 + 256 + 16 + 552 + 16 = 856
        """
        rng = np.random.default_rng(42)
        params = init_transformer_decoder_params(num_layers=1, d_model=8, d_ff=32, rng=rng)
        counts = count_parameters(params)

        assert counts["layer_0/ln1"] == 16
        assert counts["layer_0/attn"] == 256
        assert counts["layer_0/ln2"] == 16
        assert counts["layer_0/ffn"] == 552
        assert counts["final_ln"] == 16
        assert counts["total"] == 856

    def test_multi_layer_scales_linearly(self) -> None:
        rng = np.random.default_rng(42)
        params_1 = init_transformer_decoder_params(1, d_model=16, d_ff=64, rng=rng)
        rng = np.random.default_rng(42)
        params_4 = init_transformer_decoder_params(4, d_model=16, d_ff=64, rng=rng)

        counts_1 = count_parameters(params_1)
        counts_4 = count_parameters(params_4)

        # 4-layer total should be ~4x the per-layer cost + final_ln
        per_layer = counts_1["total"] - counts_1["final_ln"]
        expected = 4 * per_layer + counts_4["final_ln"]
        assert counts_4["total"] == expected
