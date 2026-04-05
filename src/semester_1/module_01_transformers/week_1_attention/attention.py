"""Attention mechanisms from first principles.

Implements the attention functions described in "Attention Is All You Need"
(Vaswani et al., 2017) using only NumPy. No deep learning framework dependencies.

Mathematical Foundation
-----------------------
Given query Q, key K, and value V matrices, attention computes a weighted sum
of the values where the weights are determined by the compatibility of queries
with keys:

    Attention(Q, K, V) = softmax(Q @ K^T / sqrt(d_k)) @ V

where d_k is the dimensionality of the keys. The scaling factor 1/sqrt(d_k)
prevents the dot products from growing large in magnitude, which would push the
softmax into regions with extremely small gradients.

Multi-Head Attention splits Q, K, V into h parallel heads, applies attention
independently to each head, then concatenates and projects:

    MultiHead(Q, K, V) = Concat(head_1, ..., head_h) @ W_O
    where head_i = Attention(Q @ W_Q_i, K @ W_K_i, V @ W_V_i)

References
----------
- Vaswani et al., "Attention Is All You Need" (NeurIPS 2017), Section 3.2
- Dao et al., "FlashAttention" (2022) — for context on efficient implementations
"""

from dataclasses import dataclass
from typing import cast

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class AttentionOutput:
    """Result of an attention computation.

    Attributes:
        output: The attention-weighted value vectors. Shape: (..., seq_len, d_v).
        weights: The attention weight matrix. Shape: (..., seq_len_q, seq_len_k).
            Each row sums to 1.0 and represents the attention distribution
            over keys for the corresponding query position.
    """

    output: NDArray[np.floating]
    weights: NDArray[np.floating]


def softmax(x: NDArray[np.floating], axis: int = -1) -> NDArray[np.floating]:
    """Numerically stable softmax.

    Subtracts the maximum along the target axis before exponentiation to prevent
    overflow. This is mathematically equivalent to standard softmax because:

        softmax(x - c) = exp(x - c) / sum(exp(x - c))
                       = exp(x) * exp(-c) / (sum(exp(x)) * exp(-c))
                       = softmax(x)

    Args:
        x: Input array of any shape.
        axis: Axis along which to compute softmax.

    Returns:
        Array of same shape as x, with values in (0, 1) that sum to 1 along axis.
    """
    x_max = np.max(x, axis=axis, keepdims=True)
    exp_x = np.exp(x - x_max)
    return cast("NDArray[np.floating]", exp_x / np.sum(exp_x, axis=axis, keepdims=True))


def create_causal_mask(seq_len: int) -> NDArray[np.floating]:
    """Create a causal (autoregressive) attention mask.

    In autoregressive decoding, position i should only attend to positions <= i.
    This mask sets future positions to -inf so they receive zero weight after softmax.

    The resulting mask is an upper triangular matrix of -inf values:

        [[  0, -inf, -inf, -inf],
         [  0,    0, -inf, -inf],
         [  0,    0,    0, -inf],
         [  0,    0,    0,    0]]

    Args:
        seq_len: Sequence length.

    Returns:
        Mask of shape (seq_len, seq_len). Add to attention scores before softmax.
    """
    mask = np.triu(np.full((seq_len, seq_len), -np.inf), k=1)
    return mask


def scaled_dot_product_attention(
    query: NDArray[np.floating],
    key: NDArray[np.floating],
    value: NDArray[np.floating],
    mask: NDArray[np.floating] | None = None,
) -> AttentionOutput:
    """Scaled dot-product attention (Vaswani et al., 2017, Eq. 1).

    Computes: Attention(Q, K, V) = softmax(Q @ K^T / sqrt(d_k)) @ V

    The scaling factor 1/sqrt(d_k) is critical. Without it, for large d_k,
    the dot products Q @ K^T grow in magnitude proportional to d_k (assuming
    unit variance inputs), pushing softmax into saturated regions where
    gradients vanish. The scaling restores unit variance to the logits.

    Proof that variance of dot product scales with d_k:
        If q_i, k_i ~ N(0, 1) independently, then q_i * k_i has variance 1,
        and sum(q_i * k_i, i=1..d_k) has variance d_k.
        Dividing by sqrt(d_k) restores unit variance.

    Args:
        query: Query matrix. Shape: (..., seq_len_q, d_k).
        key: Key matrix. Shape: (..., seq_len_k, d_k).
        value: Value matrix. Shape: (..., seq_len_k, d_v).
        mask: Optional additive mask. Shape broadcastable to (..., seq_len_q, seq_len_k).
            Typically 0 for positions to attend to, -inf for positions to ignore.

    Returns:
        AttentionOutput with output shape (..., seq_len_q, d_v) and
        weights shape (..., seq_len_q, seq_len_k).

    Raises:
        ValueError: If key and query have different d_k, or key and value
            have different sequence length.
    """
    if query.shape[-1] != key.shape[-1]:
        raise ValueError(f"Query d_k ({query.shape[-1]}) must match key d_k ({key.shape[-1]})")
    if key.shape[-2] != value.shape[-2]:
        raise ValueError(
            f"Key seq_len ({key.shape[-2]}) must match value seq_len ({value.shape[-2]})"
        )

    d_k = query.shape[-1]
    scale = np.sqrt(d_k).astype(query.dtype)

    # Q @ K^T / sqrt(d_k)  — shape: (..., seq_len_q, seq_len_k)
    scores = np.matmul(query, key.swapaxes(-2, -1)) / scale

    if mask is not None:
        scores = scores + mask

    weights = softmax(scores, axis=-1)

    # weights @ V — shape: (..., seq_len_q, d_v)
    output = np.matmul(weights, value)

    return AttentionOutput(output=output, weights=weights)


@dataclass(frozen=True)
class MultiHeadAttentionParams:
    """Learnable parameters for multi-head attention.

    In a real Transformer these are nn.Linear layers. Here we store the raw
    weight matrices for clarity. Bias terms are omitted for simplicity
    (the original paper uses biased projections, but omitting them does not
    change the fundamental behavior).

    Shapes follow the convention: (input_dim, output_dim).
    """

    w_q: NDArray[np.floating]  # (d_model, d_model)
    w_k: NDArray[np.floating]  # (d_model, d_model)
    w_v: NDArray[np.floating]  # (d_model, d_model)
    w_o: NDArray[np.floating]  # (d_model, d_model)


def init_multi_head_attention_params(
    d_model: int,
    rng: np.random.Generator | None = None,
) -> MultiHeadAttentionParams:
    """Initialize multi-head attention parameters with Xavier uniform.

    Xavier initialization maintains variance through layers by scaling weights
    by 1/sqrt(fan_in). This keeps signal magnitude stable during both the
    forward and backward passes.

    Args:
        d_model: Model dimensionality. Must be used for all projection matrices.
        rng: Optional random generator for reproducibility.

    Returns:
        Initialized parameter set.
    """
    if rng is None:
        rng = np.random.default_rng()

    scale = np.sqrt(1.0 / d_model)

    return MultiHeadAttentionParams(
        w_q=rng.uniform(-scale, scale, (d_model, d_model)).astype(np.float64),
        w_k=rng.uniform(-scale, scale, (d_model, d_model)).astype(np.float64),
        w_v=rng.uniform(-scale, scale, (d_model, d_model)).astype(np.float64),
        w_o=rng.uniform(-scale, scale, (d_model, d_model)).astype(np.float64),
    )


@dataclass(frozen=True)
class MultiHeadAttentionOutput:
    """Result of multi-head attention.

    Attributes:
        output: Projected concatenation of all heads. Shape: (batch, seq_len, d_model).
        head_weights: Per-head attention weights. Shape: (batch, num_heads, seq_len_q, seq_len_k).
            Useful for visualization and interpretability.
    """

    output: NDArray[np.floating]
    head_weights: NDArray[np.floating]


def multi_head_attention(
    query: NDArray[np.floating],
    key: NDArray[np.floating],
    value: NDArray[np.floating],
    params: MultiHeadAttentionParams,
    num_heads: int,
    mask: NDArray[np.floating] | None = None,
) -> MultiHeadAttentionOutput:
    """Multi-head attention (Vaswani et al., 2017, Section 3.2.2).

    Instead of performing a single attention function with d_model-dimensional
    keys, values, and queries, it is beneficial to linearly project Q, K, V
    h times with different learned projections to d_k, d_k, and d_v dimensions
    respectively. Attention is performed on each of these projected versions
    in parallel, yielding d_v-dimensional outputs that are concatenated and
    projected to produce the final result.

    This allows the model to jointly attend to information from different
    representation subspaces at different positions.

    Implementation detail: rather than explicitly splitting into h separate
    weight matrices, we use a single (d_model, d_model) projection and reshape
    the output into (batch, num_heads, seq_len, d_k). This is mathematically
    equivalent and computationally more efficient.

    Args:
        query: Shape (batch, seq_len_q, d_model).
        key: Shape (batch, seq_len_k, d_model).
        value: Shape (batch, seq_len_k, d_model).
        params: Projection weight matrices.
        num_heads: Number of parallel attention heads. Must divide d_model evenly.
        mask: Optional causal mask. Shape broadcastable to (batch, 1, seq_len_q, seq_len_k).

    Returns:
        MultiHeadAttentionOutput with output shape (batch, seq_len_q, d_model).

    Raises:
        ValueError: If d_model is not divisible by num_heads.
    """
    d_model = query.shape[-1]
    if d_model % num_heads != 0:
        raise ValueError(f"d_model ({d_model}) must be divisible by num_heads ({num_heads})")

    d_k = d_model // num_heads
    batch_size = query.shape[0]
    seq_len_q = query.shape[1]
    seq_len_k = key.shape[1]

    # Linear projections: (batch, seq_len, d_model) @ (d_model, d_model)
    q_proj = np.matmul(query, params.w_q)
    k_proj = np.matmul(key, params.w_k)
    v_proj = np.matmul(value, params.w_v)

    # Reshape to (batch, num_heads, seq_len, d_k)
    # Split the d_model dimension into num_heads * d_k and transpose
    q_heads = q_proj.reshape(batch_size, seq_len_q, num_heads, d_k).transpose(0, 2, 1, 3)
    k_heads = k_proj.reshape(batch_size, seq_len_k, num_heads, d_k).transpose(0, 2, 1, 3)
    v_heads = v_proj.reshape(batch_size, seq_len_k, num_heads, d_k).transpose(0, 2, 1, 3)

    # Apply scaled dot-product attention to each head
    # q_heads shape: (batch, num_heads, seq_len_q, d_k) — batch dims are (batch, num_heads)
    attn = scaled_dot_product_attention(q_heads, k_heads, v_heads, mask=mask)

    # Concatenate heads: (batch, num_heads, seq_len_q, d_k) -> (batch, seq_len_q, d_model)
    concat = attn.output.transpose(0, 2, 1, 3).reshape(batch_size, seq_len_q, d_model)

    # Final linear projection
    output = np.matmul(concat, params.w_o)

    return MultiHeadAttentionOutput(output=output, head_weights=attn.weights)
