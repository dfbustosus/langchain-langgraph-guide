"""Positional encoding for Transformer models.

Since the Transformer contains no recurrence and no convolution, it has no
inherent notion of token order. Positional encodings are added to the input
embeddings to inject information about the relative and absolute position
of tokens in the sequence.

Mathematical Foundation
-----------------------
The sinusoidal positional encoding assigns each position a unique vector
using sine and cosine functions of different frequencies:

    PE(pos, 2i)   = sin(pos / 10000^(2i / d_model))
    PE(pos, 2i+1) = cos(pos / 10000^(2i / d_model))

Key properties:
1. Each dimension corresponds to a sinusoid with wavelength forming a geometric
   progression from 2*pi to 10000*2*pi.
2. For any fixed offset k, PE(pos+k) can be represented as a linear function
   of PE(pos), enabling the model to learn relative positions.
   Proof: sin(a+b) = sin(a)cos(b) + cos(a)sin(b) — the transformation from
   PE(pos) to PE(pos+k) is a rotation matrix depending only on k, not pos.
3. The dot product PE(pos_a) . PE(pos_b) depends only on (pos_a - pos_b),
   making it a translation-invariant distance measure.

Alternatives (not implemented here, covered in Wednesday's lecture):
- Learned positional embeddings (BERT, GPT-2)
- Rotary Position Embeddings (RoPE) — Su et al., 2021
- ALiBi (Attention with Linear Biases) — Press et al., 2021

References
----------
- Vaswani et al., "Attention Is All You Need" (NeurIPS 2017), Section 3.5
"""

from typing import cast

import numpy as np
from numpy.typing import NDArray


def sinusoidal_positional_encoding(
    seq_len: int,
    d_model: int,
) -> NDArray[np.floating]:
    """Generate sinusoidal positional encodings.

    Implements the encoding scheme from Vaswani et al. (2017), Eq. 3-4:

        PE(pos, 2i)   = sin(pos / 10000^(2i / d_model))
        PE(pos, 2i+1) = cos(pos / 10000^(2i / d_model))

    The base frequency 10000 was chosen empirically. The geometric progression
    of wavelengths means:
    - Dimension 0-1: wavelength = 2*pi (captures adjacent positions)
    - Last dimensions: wavelength = 10000*2*pi (captures global position)

    This multi-scale encoding lets the model attend to both local and global
    positional information.

    Args:
        seq_len: Number of positions to encode.
        d_model: Dimensionality of the encoding vectors. Must be even.

    Returns:
        Positional encoding matrix of shape (seq_len, d_model).

    Raises:
        ValueError: If d_model is odd.
    """
    if d_model % 2 != 0:
        raise ValueError(f"d_model must be even, got {d_model}")

    # Position indices: (seq_len, 1)
    positions = np.arange(seq_len, dtype=np.float64)[:, np.newaxis]

    # Dimension indices for the sine terms: 0, 2, 4, ..., d_model-2
    dim_indices = np.arange(0, d_model, 2, dtype=np.float64)

    # Compute the scaling factor: 10000^(2i / d_model)
    # Using log-space for numerical stability: exp(2i * -log(10000) / d_model)
    angles = positions * np.exp(dim_indices * -(np.log(10000.0) / d_model))

    # Interleave sin and cos
    encoding = np.zeros((seq_len, d_model), dtype=np.float64)
    encoding[:, 0::2] = np.sin(angles)
    encoding[:, 1::2] = np.cos(angles)

    return encoding


def relative_position_bias(
    encoding: NDArray[np.floating],
) -> NDArray[np.floating]:
    """Compute the pairwise dot-product matrix of positional encodings.

    This demonstrates a key property of sinusoidal encodings: the dot product
    PE(a) . PE(b) depends primarily on the distance |a - b|, not on the
    absolute positions. This translation invariance arises because each
    dimension pair (sin, cos) forms a rotation in 2D, and rotations preserve
    dot products up to the angular difference.

    The resulting matrix is useful for visualization: you can observe that
    values decay smoothly with distance, confirming the encoding captures
    relative position information.

    Args:
        encoding: Positional encoding matrix of shape (seq_len, d_model).

    Returns:
        Dot-product matrix of shape (seq_len, seq_len), where entry (i, j)
        is the dot product of the positional encodings at positions i and j.
    """
    return cast("NDArray[np.floating]", np.matmul(encoding, encoding.T))
