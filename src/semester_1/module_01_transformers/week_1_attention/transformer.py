"""Minimal Transformer decoder block.

Implements a single-layer Transformer decoder from scratch in NumPy, following
the architecture described in "Attention Is All You Need" (Vaswani et al., 2017).

Architecture of a single decoder block:

    Input
      │
      ├──────────────────┐
      │                  │ (residual)
      ▼                  │
    LayerNorm            │
      │                  │
      ▼                  │
    Masked Multi-Head    │
    Self-Attention       │
      │                  │
      ▼                  │
    Add ◄────────────────┘
      │
      ├──────────────────┐
      │                  │ (residual)
      ▼                  │
    LayerNorm            │
      │                  │
      ▼                  │
    Feed-Forward         │
    Network              │
      │                  │
      ▼                  │
    Add ◄────────────────┘
      │
      ▼
    Output

Note: We use Pre-LN (layer norm before sublayer) rather than Post-LN
(layer norm after add) as used in the original paper. Pre-LN is the modern
default because it stabilizes training and removes the need for a learning
rate warmup. GPT-2, LLaMA, and most modern architectures use Pre-LN.

References
----------
- Vaswani et al., "Attention Is All You Need" (NeurIPS 2017), Section 3.1, 3.3
- Xiong et al., "On Layer Normalization in the Transformer Architecture" (ICML 2020)
"""

from dataclasses import dataclass
from typing import cast

import numpy as np
from numpy.typing import NDArray

from src.semester_1.module_01_transformers.week_1_attention.attention import (
    MultiHeadAttentionOutput,
    MultiHeadAttentionParams,
    create_causal_mask,
    init_multi_head_attention_params,
    multi_head_attention,
)


def layer_norm(
    x: NDArray[np.floating],
    gamma: NDArray[np.floating],
    beta: NDArray[np.floating],
    eps: float = 1e-5,
) -> NDArray[np.floating]:
    """Layer normalization (Ba et al., 2016).

    Normalizes the last dimension of the input to zero mean and unit variance,
    then applies a learned affine transformation (gamma * x_norm + beta).

    Unlike batch normalization, layer norm operates on the feature dimension
    independently for each sample, making it well-suited for variable-length
    sequences and small batch sizes.

    Computation:
        mean = mean(x, axis=-1)
        var = var(x, axis=-1)
        x_norm = (x - mean) / sqrt(var + eps)
        output = gamma * x_norm + beta

    Args:
        x: Input tensor. Shape: (..., d_model).
        gamma: Scale parameter. Shape: (d_model,).
        beta: Shift parameter. Shape: (d_model,).
        eps: Small constant for numerical stability in division.

    Returns:
        Normalized tensor of same shape as x.
    """
    mean = np.mean(x, axis=-1, keepdims=True)
    var = np.var(x, axis=-1, keepdims=True)
    x_norm = (x - mean) / np.sqrt(var + eps)
    return cast("NDArray[np.floating]", gamma * x_norm + beta)


def feed_forward(
    x: NDArray[np.floating],
    w1: NDArray[np.floating],
    b1: NDArray[np.floating],
    w2: NDArray[np.floating],
    b2: NDArray[np.floating],
) -> NDArray[np.floating]:
    """Position-wise feed-forward network (Vaswani et al., 2017, Eq. 2).

    Applies two linear transformations with a ReLU activation in between:

        FFN(x) = max(0, x @ W1 + b1) @ W2 + b2

    The inner dimensionality d_ff is typically 4 * d_model. This expansion-
    then-contraction pattern acts as a bottleneck that forces the model to
    learn compressed representations.

    This is applied identically to each position — hence "position-wise".
    It is the Transformer's mechanism for per-token nonlinear transformation.

    Args:
        x: Input. Shape: (..., d_model).
        w1: First layer weights. Shape: (d_model, d_ff).
        b1: First layer bias. Shape: (d_ff,).
        w2: Second layer weights. Shape: (d_ff, d_model).
        b2: Second layer bias. Shape: (d_model,).

    Returns:
        Output of same shape as x: (..., d_model).
    """
    hidden = np.maximum(0, np.matmul(x, w1) + b1)  # ReLU activation
    return cast("NDArray[np.floating]", np.matmul(hidden, w2) + b2)


@dataclass(frozen=True)
class DecoderBlockParams:
    """All learnable parameters for a single decoder block.

    Contains parameters for:
    - Layer norm 1 (before self-attention)
    - Multi-head self-attention
    - Layer norm 2 (before feed-forward)
    - Feed-forward network
    """

    # Layer norm 1 (pre-attention)
    ln1_gamma: NDArray[np.floating]  # (d_model,)
    ln1_beta: NDArray[np.floating]  # (d_model,)

    # Multi-head self-attention
    attn: MultiHeadAttentionParams

    # Layer norm 2 (pre-FFN)
    ln2_gamma: NDArray[np.floating]  # (d_model,)
    ln2_beta: NDArray[np.floating]  # (d_model,)

    # Feed-forward network
    ff_w1: NDArray[np.floating]  # (d_model, d_ff)
    ff_b1: NDArray[np.floating]  # (d_ff,)
    ff_w2: NDArray[np.floating]  # (d_ff, d_model)
    ff_b2: NDArray[np.floating]  # (d_model,)


def init_decoder_block_params(
    d_model: int,
    d_ff: int,
    rng: np.random.Generator | None = None,
) -> DecoderBlockParams:
    """Initialize all parameters for a decoder block.

    Uses Xavier initialization for weight matrices and zeros for biases
    and layer norm parameters (gamma=1, beta=0).

    Args:
        d_model: Model dimensionality.
        d_ff: Feed-forward inner dimensionality. Typically 4 * d_model.
        rng: Optional random generator for reproducibility.

    Returns:
        Initialized parameter set for one decoder block.
    """
    if rng is None:
        rng = np.random.default_rng()

    ff_scale_1 = np.sqrt(1.0 / d_model)
    ff_scale_2 = np.sqrt(1.0 / d_ff)

    return DecoderBlockParams(
        ln1_gamma=np.ones(d_model, dtype=np.float64),
        ln1_beta=np.zeros(d_model, dtype=np.float64),
        attn=init_multi_head_attention_params(d_model, rng),
        ln2_gamma=np.ones(d_model, dtype=np.float64),
        ln2_beta=np.zeros(d_model, dtype=np.float64),
        ff_w1=rng.uniform(-ff_scale_1, ff_scale_1, (d_model, d_ff)).astype(np.float64),
        ff_b1=np.zeros(d_ff, dtype=np.float64),
        ff_w2=rng.uniform(-ff_scale_2, ff_scale_2, (d_ff, d_model)).astype(np.float64),
        ff_b2=np.zeros(d_model, dtype=np.float64),
    )


@dataclass(frozen=True)
class DecoderBlockOutput:
    """Result of a decoder block forward pass.

    Attributes:
        output: Block output. Shape: (batch, seq_len, d_model).
        attn_output: Full attention output including per-head weights.
    """

    output: NDArray[np.floating]
    attn_output: MultiHeadAttentionOutput


def decoder_block(
    x: NDArray[np.floating],
    params: DecoderBlockParams,
    num_heads: int,
    mask: NDArray[np.floating] | None = None,
) -> DecoderBlockOutput:
    """Single Transformer decoder block (Pre-LN variant).

    Applies masked self-attention followed by a position-wise feed-forward
    network, each wrapped in a residual connection with pre-layer-normalization.

    Pre-LN architecture (used here):
        output = x + Attention(LayerNorm(x))
        output = output + FFN(LayerNorm(output))

    Post-LN architecture (original paper, NOT used here):
        output = LayerNorm(x + Attention(x))
        output = LayerNorm(output + FFN(output))

    Pre-LN is preferred in modern architectures because:
    1. Gradients flow more directly through residual connections
    2. Training is more stable, eliminating the need for warmup
    3. GPT-2, LLaMA, and most modern architectures use this variant

    Args:
        x: Input tensor. Shape: (batch, seq_len, d_model).
        params: Block parameters.
        num_heads: Number of attention heads.
        mask: Optional causal mask. Shape: (seq_len, seq_len).

    Returns:
        DecoderBlockOutput with output shape (batch, seq_len, d_model).
    """
    # Sub-layer 1: Pre-LN + Masked Self-Attention + Residual
    x_norm1 = layer_norm(x, params.ln1_gamma, params.ln1_beta)
    attn_out = multi_head_attention(
        query=x_norm1,
        key=x_norm1,
        value=x_norm1,
        params=params.attn,
        num_heads=num_heads,
        mask=mask,
    )
    x = x + attn_out.output  # Residual connection

    # Sub-layer 2: Pre-LN + Feed-Forward + Residual
    x_norm2 = layer_norm(x, params.ln2_gamma, params.ln2_beta)
    ff_out = feed_forward(x_norm2, params.ff_w1, params.ff_b1, params.ff_w2, params.ff_b2)
    x = x + ff_out  # Residual connection

    return DecoderBlockOutput(output=x, attn_output=attn_out)


@dataclass(frozen=True)
class TransformerDecoderParams:
    """Parameters for a multi-layer Transformer decoder."""

    layers: tuple[DecoderBlockParams, ...]
    final_ln_gamma: NDArray[np.floating]  # (d_model,)
    final_ln_beta: NDArray[np.floating]  # (d_model,)


def init_transformer_decoder_params(
    num_layers: int,
    d_model: int,
    d_ff: int,
    rng: np.random.Generator | None = None,
) -> TransformerDecoderParams:
    """Initialize parameters for a multi-layer Transformer decoder.

    Args:
        num_layers: Number of decoder blocks.
        d_model: Model dimensionality.
        d_ff: Feed-forward inner dimensionality.
        rng: Optional random generator for reproducibility.

    Returns:
        Initialized parameters for the full decoder stack.
    """
    if rng is None:
        rng = np.random.default_rng()

    layers = tuple(init_decoder_block_params(d_model, d_ff, rng) for _ in range(num_layers))

    return TransformerDecoderParams(
        layers=layers,
        final_ln_gamma=np.ones(d_model, dtype=np.float64),
        final_ln_beta=np.zeros(d_model, dtype=np.float64),
    )


@dataclass(frozen=True)
class TransformerDecoderOutput:
    """Result of the full decoder stack.

    Attributes:
        output: Final decoder output. Shape: (batch, seq_len, d_model).
        layer_attention_weights: Per-layer, per-head attention weights.
            List of length num_layers, each shape (batch, num_heads, seq_len, seq_len).
    """

    output: NDArray[np.floating]
    layer_attention_weights: list[NDArray[np.floating]]


def transformer_decoder(
    x: NDArray[np.floating],
    params: TransformerDecoderParams,
    num_heads: int,
) -> TransformerDecoderOutput:
    """Multi-layer Transformer decoder with causal masking.

    Applies a stack of decoder blocks, each performing masked self-attention
    and feed-forward transformation. A final layer normalization is applied
    after the last block (standard in Pre-LN architectures).

    The causal mask ensures that position i can only attend to positions <= i,
    enforcing the autoregressive property required for language generation.

    Args:
        x: Input embeddings + positional encoding. Shape: (batch, seq_len, d_model).
        params: Decoder parameters (all layers + final LN).
        num_heads: Number of attention heads per layer.

    Returns:
        TransformerDecoderOutput with output shape (batch, seq_len, d_model)
        and per-layer attention weights for visualization.
    """
    seq_len = x.shape[1]
    mask = create_causal_mask(seq_len)

    layer_weights: list[NDArray[np.floating]] = []

    for layer_params in params.layers:
        block_out = decoder_block(x, layer_params, num_heads, mask=mask)
        x = block_out.output
        layer_weights.append(block_out.attn_output.head_weights)

    # Final layer normalization
    x = layer_norm(x, params.final_ln_gamma, params.final_ln_beta)

    return TransformerDecoderOutput(output=x, layer_attention_weights=layer_weights)


def count_parameters(params: TransformerDecoderParams) -> dict[str, int]:
    """Count the number of parameters in a Transformer decoder.

    Useful for understanding model size and comparing with published architectures.

    Args:
        params: Decoder parameters.

    Returns:
        Dictionary with parameter counts per component and total.
    """
    counts: dict[str, int] = {}

    for i, layer in enumerate(params.layers):
        prefix = f"layer_{i}"
        counts[f"{prefix}/ln1"] = layer.ln1_gamma.size + layer.ln1_beta.size
        counts[f"{prefix}/attn"] = (
            layer.attn.w_q.size + layer.attn.w_k.size + layer.attn.w_v.size + layer.attn.w_o.size
        )
        counts[f"{prefix}/ln2"] = layer.ln2_gamma.size + layer.ln2_beta.size
        counts[f"{prefix}/ffn"] = (
            layer.ff_w1.size + layer.ff_b1.size + layer.ff_w2.size + layer.ff_b2.size
        )

    counts["final_ln"] = params.final_ln_gamma.size + params.final_ln_beta.size
    counts["total"] = sum(counts.values())

    return counts
