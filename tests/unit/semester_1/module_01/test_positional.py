"""Tests for positional encoding.

Verifies mathematical properties of sinusoidal positional encodings as
described in Vaswani et al. (2017).
"""

import numpy as np
import pytest

from src.semester_1.module_01_transformers.week_1_attention.positional import (
    relative_position_bias,
    sinusoidal_positional_encoding,
)


class TestSinusoidalPositionalEncoding:
    """Tests for sinusoidal positional encoding."""

    def test_output_shape(self) -> None:
        encoding = sinusoidal_positional_encoding(seq_len=10, d_model=16)
        assert encoding.shape == (10, 16)

    def test_first_position_starts_with_zero_sine(self) -> None:
        """sin(0) = 0 for all frequencies, so PE(0, 2i) = 0."""
        encoding = sinusoidal_positional_encoding(seq_len=1, d_model=8)
        np.testing.assert_allclose(encoding[0, 0::2], 0.0, atol=1e-15)

    def test_first_position_cosine_is_one(self) -> None:
        """cos(0) = 1 for all frequencies, so PE(0, 2i+1) = 1."""
        encoding = sinusoidal_positional_encoding(seq_len=1, d_model=8)
        np.testing.assert_allclose(encoding[0, 1::2], 1.0, atol=1e-15)

    def test_values_bounded(self) -> None:
        """All values should be in [-1, 1] since sin and cos are bounded."""
        encoding = sinusoidal_positional_encoding(seq_len=1000, d_model=256)
        assert np.all(encoding >= -1.0 - 1e-10)
        assert np.all(encoding <= 1.0 + 1e-10)

    def test_unique_positions(self) -> None:
        """Each position should have a unique encoding vector."""
        encoding = sinusoidal_positional_encoding(seq_len=100, d_model=64)
        for i in range(100):
            for j in range(i + 1, 100):
                assert not np.allclose(encoding[i], encoding[j])

    def test_first_dim_highest_frequency(self) -> None:
        """Dimensions 0-1 should oscillate with the highest frequency."""
        encoding = sinusoidal_positional_encoding(seq_len=100, d_model=32)
        # Count zero crossings in the sine channel (dim 0) vs last sine channel
        sign_changes_first = np.sum(np.diff(np.sign(encoding[:, 0])) != 0)
        sign_changes_last = np.sum(np.diff(np.sign(encoding[:, -2])) != 0)
        assert sign_changes_first > sign_changes_last

    def test_odd_d_model_raises(self) -> None:
        with pytest.raises(ValueError, match="even"):
            sinusoidal_positional_encoding(seq_len=10, d_model=7)

    def test_norm_approximately_constant(self) -> None:
        """The L2 norm of each position's encoding should be approximately constant.

        Since sin^2 + cos^2 = 1 for each dimension pair, the squared norm of each
        position vector is approximately d_model / 2 (each of d_model/2 pairs
        contributes 1).
        """
        d_model = 128
        encoding = sinusoidal_positional_encoding(seq_len=50, d_model=d_model)
        norms = np.linalg.norm(encoding, axis=-1)
        expected_norm = np.sqrt(d_model / 2)
        np.testing.assert_allclose(norms, expected_norm, atol=0.01)


class TestRelativePositionBias:
    """Tests for the positional encoding dot-product matrix."""

    def test_symmetric(self) -> None:
        encoding = sinusoidal_positional_encoding(seq_len=20, d_model=32)
        bias = relative_position_bias(encoding)
        np.testing.assert_allclose(bias, bias.T, atol=1e-10)

    def test_diagonal_maximum(self) -> None:
        """Self-similarity (diagonal) should be the maximum in each row."""
        encoding = sinusoidal_positional_encoding(seq_len=30, d_model=64)
        bias = relative_position_bias(encoding)
        for i in range(30):
            assert np.argmax(bias[i]) == i

    def test_similarity_decreases_with_distance(self) -> None:
        """Nearby positions should be more similar than distant ones.

        Specifically, for position 0, similarity should generally decrease
        as the distance increases (with local oscillations).
        """
        encoding = sinusoidal_positional_encoding(seq_len=50, d_model=128)
        bias = relative_position_bias(encoding)

        # Average similarity at different distance ranges
        avg_close = np.mean(bias[0, 1:5])  # Distance 1-4
        avg_far = np.mean(bias[0, 20:25])  # Distance 20-24
        assert avg_close > avg_far

    def test_translation_invariance(self) -> None:
        """Dot product PE(a) . PE(b) should depend primarily on |a - b|.

        The similarity at distance d should be approximately constant
        regardless of the absolute positions.
        """
        encoding = sinusoidal_positional_encoding(seq_len=100, d_model=128)
        bias = relative_position_bias(encoding)

        # Compare similarity at distance 5 from different starting positions
        similarities_at_d5 = [bias[i, i + 5] for i in range(0, 50)]
        # Should have low variance (translation invariant)
        assert np.std(similarities_at_d5) < 0.5
