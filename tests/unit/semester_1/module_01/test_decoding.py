"""Tests for autoregressive decoding strategies."""

import numpy as np
import pytest

from src.semester_1.module_01_transformers.week_3_inference.decoding import (
    BeamHypothesis,
    beam_search,
    compare_decoding_strategies,
    greedy_decode,
    sample_with_temperature,
    top_k_sample,
    top_p_sample,
)


class TestGreedyDecode:
    """Tests for greedy decoding."""

    def test_selects_argmax(self) -> None:
        logits = np.array([[0.0, 1.0, 2.0], [3.0, 0.0, 1.0]])
        ids = greedy_decode(logits)
        np.testing.assert_array_equal(ids, [2, 0])

    def test_deterministic(self) -> None:
        rng = np.random.default_rng(42)
        logits = rng.normal(0, 1, (10, 50))
        ids1 = greedy_decode(logits)
        ids2 = greedy_decode(logits)
        np.testing.assert_array_equal(ids1, ids2)

    def test_correct_shape(self) -> None:
        logits = np.random.default_rng(0).normal(0, 1, (20, 100))
        ids = greedy_decode(logits)
        assert ids.shape == (20,)


class TestTemperatureSampling:
    """Tests for temperature-scaled sampling."""

    def test_returns_valid_token(self) -> None:
        logits = np.array([1.0, 2.0, 3.0])
        rng = np.random.default_rng(42)
        token = sample_with_temperature(logits, temperature=1.0, rng=rng)
        assert 0 <= token < 3

    def test_low_temperature_converges_to_argmax(self) -> None:
        """At very low temperature, should almost always pick the max."""
        logits = np.array([0.0, 0.0, 10.0, 0.0])
        rng = np.random.default_rng(42)
        tokens = [sample_with_temperature(logits, temperature=0.01, rng=rng) for _ in range(100)]
        assert tokens.count(2) > 95

    def test_high_temperature_is_more_uniform(self) -> None:
        """At high temperature, distribution should be more spread."""
        logits = np.array([0.0, 0.0, 5.0, 0.0, 0.0])
        rng = np.random.default_rng(42)
        tokens_low = [sample_with_temperature(logits, 0.1, rng=rng) for _ in range(500)]
        rng2 = np.random.default_rng(42)
        tokens_high = [sample_with_temperature(logits, 5.0, rng=rng2) for _ in range(500)]
        assert len(set(tokens_high)) >= len(set(tokens_low))

    def test_invalid_temperature_raises(self) -> None:
        with pytest.raises(ValueError, match="positive"):
            sample_with_temperature(np.array([1.0, 2.0]), temperature=0.0)

        with pytest.raises(ValueError, match="positive"):
            sample_with_temperature(np.array([1.0, 2.0]), temperature=-1.0)


class TestTopKSampling:
    """Tests for top-k sampling."""

    def test_returns_valid_token(self) -> None:
        logits = np.array([1.0, 5.0, 2.0, 8.0, 3.0])
        rng = np.random.default_rng(42)
        token = top_k_sample(logits, k=2, rng=rng)
        assert 0 <= token < 5

    def test_k1_is_greedy(self) -> None:
        """top-k with k=1 should always return the argmax."""
        logits = np.array([1.0, 5.0, 2.0, 8.0, 3.0])
        rng = np.random.default_rng(42)
        tokens = [top_k_sample(logits, k=1, rng=rng) for _ in range(50)]
        assert all(t == 3 for t in tokens)

    def test_restricts_to_top_k(self) -> None:
        """With large logit gap, should only sample from top-k."""
        logits = np.array([0.0, 0.0, 100.0, 100.0, 0.0])
        rng = np.random.default_rng(42)
        tokens = {top_k_sample(logits, k=2, rng=rng) for _ in range(100)}
        assert tokens <= {2, 3}

    def test_invalid_k_raises(self) -> None:
        with pytest.raises(ValueError, match="k must be"):
            top_k_sample(np.array([1.0, 2.0]), k=0)


class TestTopPSampling:
    """Tests for nucleus (top-p) sampling."""

    def test_returns_valid_token(self) -> None:
        logits = np.array([1.0, 5.0, 2.0, 8.0, 3.0])
        rng = np.random.default_rng(42)
        token = top_p_sample(logits, p=0.9, rng=rng)
        assert 0 <= token < 5

    def test_p1_samples_all(self) -> None:
        """p=1.0 should sample from all tokens."""
        logits = np.zeros(10)  # Uniform
        rng = np.random.default_rng(42)
        tokens = {top_p_sample(logits, p=1.0, temperature=1.0, rng=rng) for _ in range(500)}
        # Should see most tokens with uniform logits
        assert len(tokens) >= 5

    def test_small_p_restricts_vocabulary(self) -> None:
        """Small p should concentrate on the highest-probability tokens."""
        logits = np.array([0.0, 0.0, 0.0, 20.0, 0.0])
        rng = np.random.default_rng(42)
        tokens = {top_p_sample(logits, p=0.1, rng=rng) for _ in range(50)}
        assert 3 in tokens

    def test_invalid_p_raises(self) -> None:
        with pytest.raises(ValueError, match="p must be"):
            top_p_sample(np.array([1.0, 2.0]), p=0.0)

        with pytest.raises(ValueError, match="p must be"):
            top_p_sample(np.array([1.0, 2.0]), p=1.5)


class TestBeamSearch:
    """Tests for beam search decoding."""

    def test_returns_correct_number_of_beams(self) -> None:
        def logits_fn(tokens: list[int]) -> np.ndarray:
            return np.random.default_rng(42 + len(tokens)).normal(0, 1, (5,))

        results = beam_search(logits_fn, beam_width=3, max_steps=4, vocab_size=5)
        assert len(results) == 3

    def test_best_beam_has_highest_score(self) -> None:
        def logits_fn(tokens: list[int]) -> np.ndarray:
            return np.random.default_rng(42 + len(tokens)).normal(0, 1, (5,))

        results = beam_search(logits_fn, beam_width=3, max_steps=4, vocab_size=5)
        assert results[0].log_prob >= results[-1].log_prob

    def test_eos_terminates_beam(self) -> None:
        """Beams that hit EOS should be in the results."""
        call_count = 0

        def logits_fn(tokens: list[int]) -> np.ndarray:
            nonlocal call_count
            call_count += 1
            logits = np.zeros(4)
            # Make EOS (token 3) very likely at step 2
            if len(tokens) >= 1:
                logits[3] = 10.0
            return logits

        results = beam_search(logits_fn, beam_width=2, max_steps=5, vocab_size=4, eos_token=3)
        # Should have terminated early due to EOS
        assert any(3 in h.token_ids for h in results)

    def test_all_hypotheses_are_typed(self) -> None:
        def logits_fn(tokens: list[int]) -> np.ndarray:
            return np.zeros(3)

        results = beam_search(logits_fn, beam_width=2, max_steps=2, vocab_size=3)
        assert all(isinstance(h, BeamHypothesis) for h in results)


class TestCompareDecodingStrategies:
    """Tests for the comparison utility."""

    def test_returns_four_strategies(self) -> None:
        logits = np.random.default_rng(42).normal(0, 1, (10, 20))
        results = compare_decoding_strategies(logits)
        assert len(results) == 4

    def test_greedy_has_highest_log_prob(self) -> None:
        """Greedy should have the highest cumulative log-prob in most cases."""
        logits = np.random.default_rng(42).normal(0, 2, (10, 20))
        results = compare_decoding_strategies(logits)
        greedy_lp = results[0].log_prob  # First result is greedy
        for r in results[1:]:
            # Allow some tolerance — sampling can sometimes beat greedy
            assert r.log_prob <= greedy_lp + 2.0

    def test_all_results_have_correct_length(self) -> None:
        seq_len = 15
        logits = np.random.default_rng(42).normal(0, 1, (seq_len, 30))
        results = compare_decoding_strategies(logits)
        for r in results:
            assert len(r.token_ids) == seq_len
