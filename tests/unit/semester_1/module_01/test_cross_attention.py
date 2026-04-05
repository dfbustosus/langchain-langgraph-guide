"""Tests for cross-attention and encoder-decoder architecture.

Verifies mathematical correctness of cross-attention, encoder blocks,
and encoder-decoder decoder blocks.
"""

import numpy as np

from src.semester_1.module_01_transformers.week_1_attention.attention import (
    create_causal_mask,
    init_multi_head_attention_params,
)
from src.semester_1.module_01_transformers.week_1_attention.cross_attention import (
    EncoderDecoderBlockOutput,
    cross_attention,
    encoder_block,
    encoder_decoder_block,
    init_encoder_decoder_block_params,
)
from src.semester_1.module_01_transformers.week_1_attention.transformer import (
    init_decoder_block_params,
)


class TestCrossAttention:
    """Tests for the cross_attention function."""

    def test_output_shape(self) -> None:
        """Output shape should be (batch, seq_dec, d_model)."""
        rng = np.random.default_rng(42)
        d_model = 32
        num_heads = 4
        seq_dec, seq_enc = 5, 10

        decoder_input = rng.standard_normal((2, seq_dec, d_model))
        encoder_output = rng.standard_normal((2, seq_enc, d_model))
        params = init_multi_head_attention_params(d_model, rng)

        result = cross_attention(decoder_input, encoder_output, encoder_output, params, num_heads)

        assert result.output.shape == (2, seq_dec, d_model)

    def test_weights_shape_is_dec_by_enc(self) -> None:
        """Attention weights should be (batch, heads, seq_dec, seq_enc)."""
        rng = np.random.default_rng(42)
        d_model = 32
        num_heads = 4
        seq_dec, seq_enc = 5, 10

        decoder_input = rng.standard_normal((1, seq_dec, d_model))
        encoder_output = rng.standard_normal((1, seq_enc, d_model))
        params = init_multi_head_attention_params(d_model, rng)

        result = cross_attention(decoder_input, encoder_output, encoder_output, params, num_heads)

        assert result.head_weights.shape == (1, num_heads, seq_dec, seq_enc)

    def test_weights_sum_to_one_over_encoder(self) -> None:
        """Each decoder position's weights should sum to 1 over encoder positions."""
        rng = np.random.default_rng(42)
        d_model = 32
        num_heads = 4

        decoder_input = rng.standard_normal((1, 4, d_model))
        encoder_output = rng.standard_normal((1, 8, d_model))
        params = init_multi_head_attention_params(d_model, rng)

        result = cross_attention(decoder_input, encoder_output, encoder_output, params, num_heads)

        row_sums = np.sum(result.head_weights, axis=-1)
        np.testing.assert_allclose(row_sums, 1.0, atol=1e-6)

    def test_no_causal_mask_applied(self) -> None:
        """Cross-attention should have NO causal masking — all encoder positions visible."""
        rng = np.random.default_rng(42)
        d_model = 32
        num_heads = 4

        decoder_input = rng.standard_normal((1, 4, d_model))
        encoder_output = rng.standard_normal((1, 8, d_model))
        params = init_multi_head_attention_params(d_model, rng)

        result = cross_attention(decoder_input, encoder_output, encoder_output, params, num_heads)

        # All weights should be > 0 (no masking zeroes them out)
        assert np.all(result.head_weights > 0)

    def test_different_seq_lengths(self) -> None:
        """Encoder and decoder can have very different sequence lengths."""
        rng = np.random.default_rng(42)
        d_model = 16
        num_heads = 2

        # Short decoder, long encoder (typical in translation)
        decoder_input = rng.standard_normal((1, 3, d_model))
        encoder_output = rng.standard_normal((1, 50, d_model))
        params = init_multi_head_attention_params(d_model, rng)

        result = cross_attention(decoder_input, encoder_output, encoder_output, params, num_heads)

        assert result.output.shape == (1, 3, d_model)
        assert result.head_weights.shape == (1, num_heads, 3, 50)


class TestEncoderBlock:
    """Tests for the encoder block (bidirectional attention)."""

    def test_output_shape(self) -> None:
        rng = np.random.default_rng(42)
        d_model = 32
        seq_len = 8
        x = rng.standard_normal((1, seq_len, d_model))
        params = init_decoder_block_params(d_model, d_model * 4, rng)

        output = encoder_block(x, params, num_heads=4)

        assert output.shape == (1, seq_len, d_model)

    def test_bidirectional_attention(self) -> None:
        """Encoder should use bidirectional attention — earlier positions can
        attend to later positions (unlike causal decoder)."""
        rng = np.random.default_rng(42)
        d_model = 32
        num_heads = 4
        seq_len = 4
        params = init_decoder_block_params(d_model, d_model * 4, rng)

        x = rng.standard_normal((1, seq_len, d_model))

        # Run encoder (bidirectional) and get output
        enc_out = encoder_block(x, params, num_heads=num_heads)

        # Run the same block as causal decoder for comparison
        from src.semester_1.module_01_transformers.week_1_attention.transformer import (
            decoder_block as causal_decoder_block,
        )

        dec_out = causal_decoder_block(
            x, params, num_heads=num_heads, mask=create_causal_mask(seq_len)
        )

        # Encoder and decoder outputs should differ because encoder sees
        # future tokens (bidirectional) while decoder does not (causal).
        # The LAST position should be identical (both see all previous tokens
        # and itself), but earlier positions should differ.
        assert not np.allclose(enc_out[0, 0], dec_out.output[0, 0])


class TestEncoderDecoderBlock:
    """Tests for the full encoder-decoder decoder block."""

    def test_output_shape(self) -> None:
        rng = np.random.default_rng(42)
        d_model = 32
        seq_dec, seq_enc = 5, 10
        params = init_encoder_decoder_block_params(d_model, d_model * 4, rng)

        x = rng.standard_normal((1, seq_dec, d_model))
        enc_out = rng.standard_normal((1, seq_enc, d_model))

        result = encoder_decoder_block(x, enc_out, params, num_heads=4)

        assert isinstance(result, EncoderDecoderBlockOutput)
        assert result.output.shape == (1, seq_dec, d_model)

    def test_self_attn_weights_shape(self) -> None:
        rng = np.random.default_rng(42)
        d_model = 32
        num_heads = 4
        seq_dec, seq_enc = 5, 10
        params = init_encoder_decoder_block_params(d_model, d_model * 4, rng)

        x = rng.standard_normal((1, seq_dec, d_model))
        enc_out = rng.standard_normal((1, seq_enc, d_model))

        result = encoder_decoder_block(x, enc_out, params, num_heads=num_heads)

        # Self-attention: decoder attends to decoder (seq_dec x seq_dec)
        assert result.self_attn_weights.shape == (1, num_heads, seq_dec, seq_dec)

    def test_cross_attn_weights_shape(self) -> None:
        rng = np.random.default_rng(42)
        d_model = 32
        num_heads = 4
        seq_dec, seq_enc = 5, 10
        params = init_encoder_decoder_block_params(d_model, d_model * 4, rng)

        x = rng.standard_normal((1, seq_dec, d_model))
        enc_out = rng.standard_normal((1, seq_enc, d_model))

        result = encoder_decoder_block(x, enc_out, params, num_heads=num_heads)

        # Cross-attention: decoder attends to encoder (seq_dec x seq_enc)
        assert result.cross_attn_weights.shape == (1, num_heads, seq_dec, seq_enc)

    def test_causal_masking_in_self_attention(self) -> None:
        """Self-attention within the block should respect causal masking."""
        rng = np.random.default_rng(42)
        d_model = 32
        seq_dec = 6
        params = init_encoder_decoder_block_params(d_model, d_model * 4, rng)

        x = rng.standard_normal((1, seq_dec, d_model))
        enc_out = rng.standard_normal((1, 8, d_model))
        mask = create_causal_mask(seq_dec)

        result = encoder_decoder_block(x, enc_out, params, num_heads=4, self_attn_mask=mask)

        # Upper triangle of self-attention weights should be ~0
        for h in range(4):
            for i in range(seq_dec):
                for j in range(i + 1, seq_dec):
                    assert result.self_attn_weights[0, h, i, j] < 1e-10

    def test_encoder_output_influences_result(self) -> None:
        """Changing encoder output should change the decoder block output."""
        rng = np.random.default_rng(42)
        d_model = 32
        params = init_encoder_decoder_block_params(d_model, d_model * 4, rng)

        x = rng.standard_normal((1, 4, d_model))
        enc1 = rng.standard_normal((1, 8, d_model))
        enc2 = rng.standard_normal((1, 8, d_model))

        result1 = encoder_decoder_block(x, enc1, params, num_heads=4)
        result2 = encoder_decoder_block(x, enc2, params, num_heads=4)

        assert not np.allclose(result1.output, result2.output)

    def test_residual_connection(self) -> None:
        """Output should be close to input when params are small, due to residual."""
        rng = np.random.default_rng(42)
        d_model = 32
        params = init_encoder_decoder_block_params(d_model, d_model * 4, rng)

        x = rng.standard_normal((1, 4, d_model)) * 100  # Large input
        enc_out = rng.standard_normal((1, 6, d_model)) * 0.001  # Tiny encoder

        result = encoder_decoder_block(x, enc_out, params, num_heads=4)

        # With large x and small encoder output, residual dominates
        correlation = np.corrcoef(x.flatten(), result.output.flatten())[0, 1]
        assert correlation > 0.5
