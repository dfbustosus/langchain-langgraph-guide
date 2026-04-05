"""Tests for Rotary Position Embeddings (RoPE).

Verifies mathematical properties of RoPE including rotation invariance,
relative position dependency, and correctness of the implementation.
"""

import numpy as np
import pytest

from src.semester_1.module_01_transformers.week_1_attention.rope import (
    apply_rope,
    compute_rope_angles,
    compute_rope_frequencies,
    rope_attention_scores,
    verify_relative_position_property,
)


class TestRoPEFrequencies:
    """Tests for compute_rope_frequencies."""

    def test_output_shape(self) -> None:
        freqs = compute_rope_frequencies(64)
        assert freqs.shape == (32,)

    def test_decreasing(self) -> None:
        """Frequencies should decrease with dimension index."""
        freqs = compute_rope_frequencies(64)
        for i in range(len(freqs) - 1):
            assert freqs[i] > freqs[i + 1]

    def test_first_frequency(self) -> None:
        """First frequency should be 1.0 (base^0 = 1)."""
        freqs = compute_rope_frequencies(64, base=10000.0)
        np.testing.assert_allclose(freqs[0], 1.0)

    def test_last_frequency(self) -> None:
        """Last frequency should be 1/base (base^(-1+2/d))."""
        d = 64
        freqs = compute_rope_frequencies(d, base=10000.0)
        expected = 1.0 / (10000.0 ** ((d - 2) / d))
        np.testing.assert_allclose(freqs[-1], expected, rtol=1e-10)

    def test_odd_d_model_raises(self) -> None:
        with pytest.raises(ValueError, match="even"):
            compute_rope_frequencies(63)

    def test_different_bases(self) -> None:
        """Higher base should give lower frequencies (longer wavelengths)."""
        freqs_low = compute_rope_frequencies(64, base=1000.0)
        freqs_high = compute_rope_frequencies(64, base=100000.0)
        # For dimension > 0, higher base = lower frequency
        assert np.all(freqs_high[1:] < freqs_low[1:])


class TestRoPEAngles:
    """Tests for compute_rope_angles."""

    def test_output_shape(self) -> None:
        freqs = compute_rope_frequencies(64)
        angles = compute_rope_angles(16, freqs)
        assert angles.shape == (16, 32)

    def test_position_zero_is_zero(self) -> None:
        """Angles at position 0 should all be 0."""
        freqs = compute_rope_frequencies(64)
        angles = compute_rope_angles(16, freqs)
        np.testing.assert_allclose(angles[0], 0.0)

    def test_linear_in_position(self) -> None:
        """Angles should increase linearly with position for each frequency."""
        freqs = compute_rope_frequencies(32)
        angles = compute_rope_angles(10, freqs)

        # Check that angle[pos, i] = pos * freq[i]
        for pos in range(10):
            for i in range(16):
                expected = pos * freqs[i]
                np.testing.assert_allclose(angles[pos, i], expected)


class TestApplyRoPE:
    """Tests for apply_rope."""

    def test_output_shape_preserved(self) -> None:
        """RoPE should not change the shape of the input."""
        rng = np.random.default_rng(42)
        x = rng.standard_normal((2, 8, 64))
        freqs = compute_rope_frequencies(64)
        angles = compute_rope_angles(8, freqs)

        rotated = apply_rope(x, angles)
        assert rotated.shape == x.shape

    def test_norm_preserved(self) -> None:
        """Rotation should preserve vector norms (rotations are orthogonal)."""
        rng = np.random.default_rng(42)
        x = rng.standard_normal((1, 16, 32))
        freqs = compute_rope_frequencies(32)
        angles = compute_rope_angles(16, freqs)

        rotated = apply_rope(x, angles)

        original_norms = np.linalg.norm(x, axis=-1)
        rotated_norms = np.linalg.norm(rotated, axis=-1)
        np.testing.assert_allclose(original_norms, rotated_norms, atol=1e-10)

    def test_position_zero_no_rotation(self) -> None:
        """At position 0, all angles are 0, so rotation is identity."""
        rng = np.random.default_rng(42)
        x = rng.standard_normal((1, 1, 32))
        freqs = compute_rope_frequencies(32)
        angles = compute_rope_angles(1, freqs)

        rotated = apply_rope(x, angles)
        np.testing.assert_allclose(rotated, x, atol=1e-10)

    def test_different_positions_different_rotations(self) -> None:
        """The same vector at different positions should produce different results."""
        rng = np.random.default_rng(42)
        vec = rng.standard_normal((1, 1, 32))
        x = np.concatenate([vec, vec], axis=1)  # Same vector at pos 0 and 1

        freqs = compute_rope_frequencies(32)
        angles = compute_rope_angles(2, freqs)

        rotated = apply_rope(x, angles)

        # Position 0 and 1 should differ (different rotations applied)
        assert not np.allclose(rotated[0, 0], rotated[0, 1])

    def test_batch_independence(self) -> None:
        """RoPE should apply independently to each batch element."""
        rng = np.random.default_rng(42)
        x1 = rng.standard_normal((1, 4, 16))
        x2 = rng.standard_normal((1, 4, 16))
        x_batch = np.concatenate([x1, x2], axis=0)

        freqs = compute_rope_frequencies(16)
        angles = compute_rope_angles(4, freqs)

        rot_batch = apply_rope(x_batch, angles)
        rot_1 = apply_rope(x1, angles)
        rot_2 = apply_rope(x2, angles)

        np.testing.assert_allclose(rot_batch[0], rot_1[0], atol=1e-10)
        np.testing.assert_allclose(rot_batch[1], rot_2[0], atol=1e-10)


class TestRoPEAttentionScores:
    """Tests for RoPE-modified attention scores."""

    def test_output_shape(self) -> None:
        rng = np.random.default_rng(42)
        d_model = 32
        q = rng.standard_normal((1, 8, d_model))
        k = rng.standard_normal((1, 8, d_model))
        freqs = compute_rope_frequencies(d_model)

        scores = rope_attention_scores(q, k, freqs)
        assert scores.shape == (1, 8, 8)

    def test_scaling_applied(self) -> None:
        """Scores should be scaled by 1/sqrt(d_k)."""
        rng = np.random.default_rng(42)
        d_model = 64
        q = rng.standard_normal((1, 4, d_model))
        k = rng.standard_normal((1, 4, d_model))
        freqs = compute_rope_frequencies(d_model)

        scores = rope_attention_scores(q, k, freqs)

        # Variance of scaled scores should be ~1 for unit-variance inputs
        # (after RoPE, which preserves norms)
        assert np.var(scores) < 5.0  # Should be O(1), not O(d)


class TestRelativePositionProperty:
    """Tests for the key mathematical property of RoPE."""

    def test_translation_invariance(self) -> None:
        """score(m, n) should depend only on (n - m), not on absolute m, n.

        This is the fundamental property that makes RoPE work.
        """
        result = verify_relative_position_property(d_model=64, seq_len=16)

        # max_violation should be essentially zero (up to floating point)
        assert float(result["max_violation"]) < 1e-10
        assert bool(result["is_translation_invariant"])

    def test_invariance_different_d_model(self) -> None:
        """Property should hold for any d_model."""
        for d_model in [16, 32, 128]:
            result = verify_relative_position_property(d_model=d_model, seq_len=10)
            assert float(result["max_violation"]) < 1e-9

    def test_invariance_different_base(self) -> None:
        """Property should hold regardless of the base frequency."""
        for base in [100.0, 10000.0, 500000.0]:
            result = verify_relative_position_property(d_model=32, seq_len=12, base=base)
            assert float(result["max_violation"]) < 1e-9

    def test_scores_matrix_shape(self) -> None:
        result = verify_relative_position_property(d_model=32, seq_len=8)
        assert result["scores"].shape == (8, 8)
