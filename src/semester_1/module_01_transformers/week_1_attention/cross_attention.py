"""Cross-attention (encoder-decoder attention) from first principles.

In the original Transformer, the decoder attends to the encoder output via
cross-attention. Unlike self-attention where Q, K, V all come from the same
sequence, in cross-attention:

    - Q comes from the decoder (the sequence being generated)
    - K, V come from the encoder (the conditioning context)

This allows each decoder position to attend over all encoder positions,
which is the mechanism that enables sequence-to-sequence tasks like
translation, summarization, and speech recognition.

Mathematical Foundation
-----------------------
Cross-attention uses the same scaled dot-product formula:

    CrossAttention(Q_dec, K_enc, V_enc) = softmax(Q_dec @ K_enc^T / sqrt(d_k)) @ V_enc

Key difference from self-attention:
    - Self-attention: Q, K, V all derived from the same input X
      Q = X @ W_Q, K = X @ W_K, V = X @ W_V

    - Cross-attention: Q from decoder, K/V from encoder output
      Q = X_dec @ W_Q, K = X_enc @ W_K, V = X_enc @ W_V

    - The sequence lengths of Q and K/V can differ:
      Q shape: (batch, seq_len_dec, d_model)
      K shape: (batch, seq_len_enc, d_model)
      Result: (batch, seq_len_dec, d_model)

In the full encoder-decoder Transformer, a decoder block has three sub-layers:
    1. Masked self-attention (causal, decoder attends to itself)
    2. Cross-attention (decoder attends to encoder)
    3. Feed-forward network

Modern decoder-only models (GPT, LLaMA, Claude) dropped cross-attention
entirely, using only masked self-attention. However, cross-attention remains
essential in:
    - T5, BART, mBART (encoder-decoder models)
    - Whisper (speech-to-text)
    - Stable Diffusion (image generation conditioned on text)
    - Any model that needs to condition on a separate input modality

References
----------
- Vaswani et al., "Attention Is All You Need" (NeurIPS 2017), Section 3.2.3
- Raffel et al., "Exploring the Limits of Transfer Learning with a Unified
  Text-to-Text Transformer" (T5, JMLR 2020)
"""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from src.semester_1.module_01_transformers.week_1_attention.attention import (
    MultiHeadAttentionOutput,
    MultiHeadAttentionParams,
    init_multi_head_attention_params,
    multi_head_attention,
)
from src.semester_1.module_01_transformers.week_1_attention.transformer import (
    DecoderBlockParams,
    feed_forward,
    layer_norm,
)


def cross_attention(
    query_from_decoder: NDArray[np.floating],
    key_from_encoder: NDArray[np.floating],
    value_from_encoder: NDArray[np.floating],
    params: MultiHeadAttentionParams,
    num_heads: int,
) -> MultiHeadAttentionOutput:
    """Multi-head cross-attention.

    Queries come from the decoder; keys and values come from the encoder.
    This is the mechanism by which the decoder conditions on the encoder output.

    Unlike self-attention, NO causal mask is applied — the decoder should
    be able to attend to ALL encoder positions (the full source context
    is available).

    The attention weight matrix has shape (batch, num_heads, seq_dec, seq_enc),
    showing how each decoder position distributes attention over encoder positions.

    Args:
        query_from_decoder: Decoder hidden states. Shape: (batch, seq_dec, d_model).
        key_from_encoder: Encoder output. Shape: (batch, seq_enc, d_model).
        value_from_encoder: Encoder output. Shape: (batch, seq_enc, d_model).
        params: Projection matrices (W_Q, W_K, W_V, W_O).
        num_heads: Number of attention heads.

    Returns:
        MultiHeadAttentionOutput with:
            output: (batch, seq_dec, d_model)
            head_weights: (batch, num_heads, seq_dec, seq_enc)
    """
    return multi_head_attention(
        query=query_from_decoder,
        key=key_from_encoder,
        value=value_from_encoder,
        params=params,
        num_heads=num_heads,
        mask=None,  # No causal mask in cross-attention
    )


@dataclass(frozen=True)
class EncoderDecoderBlockParams:
    """Parameters for a full encoder-decoder Transformer decoder block.

    This has THREE sub-layers (vs. two in decoder-only):
        1. Masked self-attention (causal)
        2. Cross-attention (encoder-decoder)
        3. Feed-forward network
    Each with its own layer norm.
    """

    # Sub-layer 1: Masked self-attention
    ln1_gamma: NDArray[np.floating]
    ln1_beta: NDArray[np.floating]
    self_attn: MultiHeadAttentionParams

    # Sub-layer 2: Cross-attention
    ln2_gamma: NDArray[np.floating]
    ln2_beta: NDArray[np.floating]
    cross_attn: MultiHeadAttentionParams

    # Sub-layer 3: Feed-forward
    ln3_gamma: NDArray[np.floating]
    ln3_beta: NDArray[np.floating]
    ff_w1: NDArray[np.floating]
    ff_b1: NDArray[np.floating]
    ff_w2: NDArray[np.floating]
    ff_b2: NDArray[np.floating]


def init_encoder_decoder_block_params(
    d_model: int,
    d_ff: int,
    rng: np.random.Generator | None = None,
) -> EncoderDecoderBlockParams:
    """Initialize parameters for an encoder-decoder decoder block.

    Args:
        d_model: Model dimensionality.
        d_ff: Feed-forward inner dimensionality.
        rng: Random generator for reproducibility.

    Returns:
        Initialized parameter set.
    """
    if rng is None:
        rng = np.random.default_rng()

    ff_scale_1 = np.sqrt(1.0 / d_model)
    ff_scale_2 = np.sqrt(1.0 / d_ff)

    return EncoderDecoderBlockParams(
        ln1_gamma=np.ones(d_model, dtype=np.float64),
        ln1_beta=np.zeros(d_model, dtype=np.float64),
        self_attn=init_multi_head_attention_params(d_model, rng),
        ln2_gamma=np.ones(d_model, dtype=np.float64),
        ln2_beta=np.zeros(d_model, dtype=np.float64),
        cross_attn=init_multi_head_attention_params(d_model, rng),
        ln3_gamma=np.ones(d_model, dtype=np.float64),
        ln3_beta=np.zeros(d_model, dtype=np.float64),
        ff_w1=rng.uniform(-ff_scale_1, ff_scale_1, (d_model, d_ff)).astype(np.float64),
        ff_b1=np.zeros(d_ff, dtype=np.float64),
        ff_w2=rng.uniform(-ff_scale_2, ff_scale_2, (d_ff, d_model)).astype(np.float64),
        ff_b2=np.zeros(d_model, dtype=np.float64),
    )


@dataclass(frozen=True)
class EncoderDecoderBlockOutput:
    """Result of an encoder-decoder decoder block.

    Attributes:
        output: Block output. Shape: (batch, seq_dec, d_model).
        self_attn_weights: Self-attention weights. Shape: (batch, heads, seq_dec, seq_dec).
        cross_attn_weights: Cross-attention weights. Shape: (batch, heads, seq_dec, seq_enc).
    """

    output: NDArray[np.floating]
    self_attn_weights: NDArray[np.floating]
    cross_attn_weights: NDArray[np.floating]


def encoder_decoder_block(
    x: NDArray[np.floating],
    encoder_output: NDArray[np.floating],
    params: EncoderDecoderBlockParams,
    num_heads: int,
    self_attn_mask: NDArray[np.floating] | None = None,
) -> EncoderDecoderBlockOutput:
    """Full encoder-decoder Transformer decoder block (Pre-LN).

    Three sub-layers with residual connections:
        1. x = x + MaskedSelfAttn(LayerNorm(x))
        2. x = x + CrossAttn(LayerNorm(x), encoder_output)
        3. x = x + FFN(LayerNorm(x))

    This is the architecture used in T5, BART, Whisper, and the original
    Transformer paper.

    Args:
        x: Decoder input. Shape: (batch, seq_dec, d_model).
        encoder_output: Encoder output to attend to. Shape: (batch, seq_enc, d_model).
        params: Block parameters.
        num_heads: Number of attention heads.
        self_attn_mask: Optional causal mask for self-attention.

    Returns:
        EncoderDecoderBlockOutput with output and both attention weight tensors.
    """
    # Sub-layer 1: Masked self-attention
    x_norm1 = layer_norm(x, params.ln1_gamma, params.ln1_beta)
    self_attn_out = multi_head_attention(
        query=x_norm1,
        key=x_norm1,
        value=x_norm1,
        params=params.self_attn,
        num_heads=num_heads,
        mask=self_attn_mask,
    )
    x = x + self_attn_out.output

    # Sub-layer 2: Cross-attention (decoder queries, encoder keys/values)
    x_norm2 = layer_norm(x, params.ln2_gamma, params.ln2_beta)
    cross_attn_out = cross_attention(
        query_from_decoder=x_norm2,
        key_from_encoder=encoder_output,
        value_from_encoder=encoder_output,
        params=params.cross_attn,
        num_heads=num_heads,
    )
    x = x + cross_attn_out.output

    # Sub-layer 3: Feed-forward
    x_norm3 = layer_norm(x, params.ln3_gamma, params.ln3_beta)
    ff_out = feed_forward(x_norm3, params.ff_w1, params.ff_b1, params.ff_w2, params.ff_b2)
    x = x + ff_out

    return EncoderDecoderBlockOutput(
        output=x,
        self_attn_weights=self_attn_out.head_weights,
        cross_attn_weights=cross_attn_out.head_weights,
    )


def encoder_block(
    x: NDArray[np.floating],
    params: DecoderBlockParams,
    num_heads: int,
) -> NDArray[np.floating]:
    """Transformer encoder block (Pre-LN).

    Two sub-layers (no masking, bidirectional attention):
        1. x = x + SelfAttn(LayerNorm(x))    [no causal mask!]
        2. x = x + FFN(LayerNorm(x))

    The encoder uses the SAME architecture as the decoder block but
    without causal masking — every position can attend to every other position.
    This is how the encoder builds a bidirectional representation of the input.

    We reuse DecoderBlockParams since the parameter shapes are identical.

    Args:
        x: Input sequence. Shape: (batch, seq_len, d_model).
        params: Block parameters (same structure as decoder block).
        num_heads: Number of attention heads.

    Returns:
        Encoder block output. Shape: (batch, seq_len, d_model).
    """
    # Sub-layer 1: Bidirectional self-attention (no mask)
    x_norm1 = layer_norm(x, params.ln1_gamma, params.ln1_beta)
    attn_out = multi_head_attention(
        query=x_norm1,
        key=x_norm1,
        value=x_norm1,
        params=params.attn,
        num_heads=num_heads,
        mask=None,  # Encoder: bidirectional attention
    )
    x = x + attn_out.output

    # Sub-layer 2: Feed-forward
    x_norm2 = layer_norm(x, params.ln2_gamma, params.ln2_beta)
    ff_out = feed_forward(x_norm2, params.ff_w1, params.ff_b1, params.ff_w2, params.ff_b2)
    x = x + ff_out

    return x
