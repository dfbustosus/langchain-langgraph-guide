"""Rotary Position Embeddings (RoPE) from first principles.

RoPE encodes position information by rotating the query and key vectors
in 2D subspaces. Unlike additive sinusoidal encodings, RoPE directly modifies
the attention score computation so that the dot product between query and key
naturally depends on their relative position.

Mathematical Foundation
-----------------------
For a d-dimensional vector, RoPE partitions it into d/2 pairs and applies
a 2D rotation to each pair:

    RoPE(x, pos) = [R(pos, theta_1) @ [x_0, x_1]^T,
                     R(pos, theta_2) @ [x_2, x_3]^T,
                     ... ]

where R(pos, theta_i) is the 2x2 rotation matrix:

    R(pos, theta_i) = [[cos(pos * theta_i), -sin(pos * theta_i)],
                        [sin(pos * theta_i),  cos(pos * theta_i)]]

and theta_i = 1 / base^(2i / d), with base typically = 10000.

Key Insight: Why rotations encode relative position
----------------------------------------------------
The dot product of two rotated vectors satisfies:

    <RoPE(q, m), RoPE(k, n)> = <R(m)q, R(n)k>
                               = q^T R(m)^T R(n) k
                               = q^T R(n - m) k

Since R(m)^T R(n) = R(n - m) (rotation matrices compose additively),
the dot product depends ONLY on the relative position (n - m), not on
absolute positions m and n individually. This is an elegant property that
sinusoidal additive encodings only approximate.

Advantages over sinusoidal positional encoding:
1. Relative position dependency is EXACT, not approximate
2. Decays naturally with distance (long-range decay)
3. Extends to arbitrary sequence lengths without retraining
4. Zero additional parameters (no learned embeddings)

Used by: LLaMA, LLaMA 2, LLaMA 3, Mistral, Mixtral, GPT-NeoX, CodeLlama,
         Qwen, Phi, DeepSeek, and most modern open-source LLMs.

References
----------
- Su et al., "RoFormer: Enhanced Transformer with Rotary Position Embedding" (2021)
- The original derivation in the paper, Section 3.4
"""

from typing import cast

import numpy as np
from numpy.typing import NDArray


def compute_rope_frequencies(
    d_model: int,
    base: float = 10000.0,
) -> NDArray[np.floating]:
    """Compute the rotation frequencies for each dimension pair.

    theta_i = 1 / base^(2i / d_model) for i = 0, 1, ..., d_model/2 - 1

    These frequencies determine the wavelength of the rotation for each
    2D subspace. Lower dimensions rotate fast (high frequency, short wavelength),
    higher dimensions rotate slowly (low frequency, long wavelength).

    This is analogous to the frequency spectrum in sinusoidal positional
    encoding, but applied multiplicatively via rotation rather than additively.

    Args:
        d_model: Model dimensionality. Must be even.
        base: Base for the frequency computation. Default 10000 (same as
            sinusoidal PE). LLaMA 3 uses 500000 for extended context.

    Returns:
        Frequency vector of shape (d_model // 2,).

    Raises:
        ValueError: If d_model is odd.
    """
    if d_model % 2 != 0:
        raise ValueError(f"d_model must be even for RoPE, got {d_model}")

    dim_indices = np.arange(0, d_model, 2, dtype=np.float64)
    frequencies = 1.0 / (base ** (dim_indices / d_model))
    return frequencies


def compute_rope_angles(
    seq_len: int,
    frequencies: NDArray[np.floating],
) -> NDArray[np.floating]:
    """Compute the rotation angles for each position and dimension pair.

    angles[pos, i] = pos * theta_i

    This is the phase of the rotation matrix R(pos, theta_i) at position pos
    for the i-th dimension pair.

    Args:
        seq_len: Number of positions.
        frequencies: Frequency vector of shape (d_model // 2,).

    Returns:
        Angle matrix of shape (seq_len, d_model // 2).
    """
    positions = np.arange(seq_len, dtype=np.float64)
    # Outer product: (seq_len,) x (d/2,) -> (seq_len, d/2)
    angles = np.outer(positions, frequencies)
    return angles


def apply_rope(
    x: NDArray[np.floating],
    angles: NDArray[np.floating],
) -> NDArray[np.floating]:
    """Apply rotary position embedding to input vectors.

    For each 2D pair (x_{2i}, x_{2i+1}) at position pos, applies rotation:

        x'_{2i}   = x_{2i}   * cos(angle) - x_{2i+1} * sin(angle)
        x'_{2i+1} = x_{2i}   * sin(angle) + x_{2i+1} * cos(angle)

    where angle = pos * theta_i.

    This is equivalent to multiplying each pair by the rotation matrix:
        [[cos(angle), -sin(angle)],
         [sin(angle),  cos(angle)]]

    Implementation note: We apply the rotation without constructing explicit
    2x2 matrices, using the trigonometric formulation directly. This is the
    standard approach used in production implementations.

    Args:
        x: Input tensor. Shape: (..., seq_len, d_model).
            d_model must be even.
        angles: Rotation angles. Shape: (seq_len, d_model // 2).

    Returns:
        Rotated tensor of same shape as x.
    """
    d_model = x.shape[-1]
    half_d = d_model // 2

    # Split into even and odd dimensions
    x_even = x[..., :half_d]  # (..., seq_len, d/2) — dimensions 0, 2, 4, ...
    x_odd = x[..., half_d:]  # (..., seq_len, d/2) — dimensions 1, 3, 5, ...

    # Broadcast angles to match batch dimensions
    # angles shape: (seq_len, d/2) -> needs to broadcast with (..., seq_len, d/2)
    cos_angles = np.cos(angles)
    sin_angles = np.sin(angles)

    # Apply rotation
    x_even_rot = x_even * cos_angles - x_odd * sin_angles
    x_odd_rot = x_even * sin_angles + x_odd * cos_angles

    # Interleave back: stack even and odd, then reshape
    # We use the same layout: first half = rotated even, second half = rotated odd
    return np.concatenate([x_even_rot, x_odd_rot], axis=-1)


def rope_attention_scores(
    query: NDArray[np.floating],
    key: NDArray[np.floating],
    frequencies: NDArray[np.floating],
) -> NDArray[np.floating]:
    """Compute attention scores with RoPE applied.

    This demonstrates the key property: after applying RoPE to both Q and K,
    the dot product Q_m^T K_n depends only on (m - n), not on m and n
    individually.

    Process:
        1. Compute angle matrices for Q and K positions
        2. Apply rotary embedding to Q and K
        3. Compute scaled dot-product scores

    Args:
        query: Query vectors. Shape: (batch, seq_q, d_model).
        key: Key vectors. Shape: (batch, seq_k, d_model).
        frequencies: RoPE frequencies. Shape: (d_model // 2,).

    Returns:
        Attention score matrix. Shape: (batch, seq_q, seq_k).
        These scores have RoPE's relative position information baked in.
    """
    seq_q = query.shape[-2]
    seq_k = key.shape[-2]
    d_k = query.shape[-1]

    angles_q = compute_rope_angles(seq_q, frequencies)
    angles_k = compute_rope_angles(seq_k, frequencies)

    q_rotated = apply_rope(query, angles_q)
    k_rotated = apply_rope(key, angles_k)

    # Scaled dot-product scores
    scale = np.sqrt(d_k).astype(query.dtype)
    scores = np.matmul(q_rotated, k_rotated.swapaxes(-2, -1)) / scale

    return cast("NDArray[np.floating]", scores)


def verify_relative_position_property(
    d_model: int,
    seq_len: int = 16,
    base: float = 10000.0,
    atol: float = 1e-10,
) -> dict[str, NDArray[np.floating]]:
    """Verify that RoPE scores depend only on relative position.

    The RoPE property states: for FIXED vectors q and k, the dot product
    <RoPE(q, m), RoPE(k, n)> depends only on (n - m), not on m and n
    individually. This is because rotations compose:
        R(m)^T R(n) = R(n - m)

    To test this, we replicate the same q vector at every position and the
    same k vector at every position, apply RoPE, compute scores, and check
    that each diagonal (constant n-m) has identical values.

    Args:
        d_model: Model dimensionality.
        seq_len: Sequence length for the test.
        base: RoPE base frequency.
        atol: Absolute tolerance for the equality check.

    Returns:
        Dictionary with:
            - 'scores': The full score matrix (seq_len, seq_len)
            - 'max_violation': Maximum deviation from translation invariance
            - 'is_translation_invariant': Whether violation < atol
    """
    rng = np.random.default_rng(42)

    # Use the SAME q vector at every position, same k at every position
    q_single = rng.standard_normal((1, 1, d_model))
    k_single = rng.standard_normal((1, 1, d_model))
    q = np.tile(q_single, (1, seq_len, 1))  # (1, seq_len, d_model)
    k = np.tile(k_single, (1, seq_len, 1))

    frequencies = compute_rope_frequencies(d_model, base)
    scores = rope_attention_scores(q, k, frequencies)[0]  # Remove batch dim

    # For each relative distance d, gather all (m, m+d) pairs and check equality
    max_violation = 0.0
    for d in range(-(seq_len - 1), seq_len):
        vals = []
        for m in range(seq_len):
            n = m + d
            if 0 <= n < seq_len:
                vals.append(float(scores[m, n]))
        if len(vals) > 1:
            spread = max(vals) - min(vals)
            max_violation = max(max_violation, spread)

    return {
        "scores": scores,
        "max_violation": np.array(max_violation),
        "is_translation_invariant": np.array(max_violation < atol),
    }
