"""Tests for speculative decoding implementation."""

import numpy as np

from src.semester_1.module_01_transformers.week_3_inference.speculative import (
    SpeculativeResult,
    acceptance_rate,
    expected_speedup,
    speculative_decode,
    verify_draft_tokens,
)


class TestVerifyDraftTokens:
    """Tests for the draft token verification algorithm."""

    def test_identical_distributions_accept_all(self) -> None:
        """When draft == target, all tokens should be accepted."""
        rng = np.random.default_rng(42)
        k, vocab = 5, 10
        probs = np.zeros((k, vocab))
        for i in range(k):
            raw = rng.dirichlet(np.ones(vocab))
            probs[i] = raw
        tokens = np.array([int(rng.choice(vocab, p=probs[i])) for i in range(k)])
        n_accepted, _final = verify_draft_tokens(probs, probs, tokens, rng)
        assert n_accepted == k

    def test_completely_wrong_draft_rejects(self) -> None:
        """When draft and target diverge maximally, acceptance should be low."""
        rng = np.random.default_rng(42)
        k, vocab = 10, 20

        # Draft puts all mass on token 0; target puts all mass on token 1
        draft_probs = np.zeros((k, vocab))
        draft_probs[:, 0] = 1.0
        target_probs = np.zeros((k, vocab))
        target_probs[:, 1] = 1.0
        draft_tokens = np.zeros(k, dtype=np.intp)

        n_accepted, _ = verify_draft_tokens(draft_probs, target_probs, draft_tokens, rng)
        assert n_accepted == 0

    def test_accepted_plus_one(self) -> None:
        """Result should have n_accepted or n_accepted+1 tokens."""
        rng = np.random.default_rng(42)
        k, vocab = 5, 10
        draft_probs = rng.dirichlet(np.ones(vocab), size=k)
        target_probs = rng.dirichlet(np.ones(vocab), size=k)
        draft_tokens = np.array([int(rng.choice(vocab, p=draft_probs[i])) for i in range(k)])

        n_accepted, final = verify_draft_tokens(draft_probs, target_probs, draft_tokens, rng)
        if n_accepted < k:
            assert len(final) == n_accepted + 1
        else:
            assert len(final) == k

    def test_deterministic_with_seed(self) -> None:
        k, vocab = 5, 10
        rng1 = np.random.default_rng(123)
        rng2 = np.random.default_rng(123)
        draft_probs = np.random.default_rng(0).dirichlet(np.ones(vocab), size=k)
        target_probs = np.random.default_rng(1).dirichlet(np.ones(vocab), size=k)
        tokens = np.arange(k) % vocab

        n1, f1 = verify_draft_tokens(draft_probs, target_probs, tokens, rng1)
        n2, f2 = verify_draft_tokens(draft_probs, target_probs, tokens, rng2)
        assert n1 == n2
        np.testing.assert_array_equal(f1, f2)


class TestAcceptanceRate:
    """Tests for expected acceptance rate computation."""

    def test_identical_distributions_rate_one(self) -> None:
        probs = np.array([0.3, 0.5, 0.2])
        alpha = acceptance_rate(probs, probs)
        np.testing.assert_allclose(alpha, 1.0, atol=1e-10)

    def test_disjoint_distributions_rate_zero(self) -> None:
        draft = np.array([1.0, 0.0, 0.0])
        target = np.array([0.0, 0.0, 1.0])
        alpha = acceptance_rate(draft, target)
        np.testing.assert_allclose(alpha, 0.0, atol=1e-10)

    def test_rate_between_zero_and_one(self) -> None:
        draft = np.array([0.7, 0.2, 0.1])
        target = np.array([0.3, 0.3, 0.4])
        alpha = acceptance_rate(draft, target)
        assert 0 < alpha < 1

    def test_batch_acceptance_rate(self) -> None:
        draft = np.array([[0.5, 0.5], [0.5, 0.5]])
        target = np.array([[0.5, 0.5], [0.5, 0.5]])
        alpha = acceptance_rate(draft, target)
        np.testing.assert_allclose(alpha, 1.0, atol=1e-10)


class TestSpeculativeDecode:
    """Tests for the full speculative decode wrapper."""

    def test_returns_speculative_result(self) -> None:
        rng = np.random.default_rng(42)
        k, vocab = 4, 8
        draft_probs = rng.dirichlet(np.ones(vocab), size=k)
        target_probs = rng.dirichlet(np.ones(vocab), size=k)
        tokens = np.array([int(rng.choice(vocab, p=draft_probs[i])) for i in range(k)])

        result = speculative_decode(draft_probs, target_probs, tokens, rng)
        assert isinstance(result, SpeculativeResult)
        assert result.draft_length == k
        assert 0 <= result.num_accepted <= k
        assert 0 <= result.acceptance_rate <= 1

    def test_identical_accepts_all(self) -> None:
        rng = np.random.default_rng(42)
        k, vocab = 6, 10
        probs = rng.dirichlet(np.ones(vocab), size=k)
        tokens = np.array([int(rng.choice(vocab, p=probs[i])) for i in range(k)])

        result = speculative_decode(probs, probs, tokens, rng)
        assert result.num_accepted == k


class TestExpectedSpeedup:
    """Tests for speedup estimation."""

    def test_perfect_acceptance_speedup(self) -> None:
        """alpha=1 should give speedup = (K+1)/(1 + K*c)."""
        s = expected_speedup(alpha=1.0, draft_length=5, cost_ratio=0.1)
        expected = 6.0 / 1.5
        np.testing.assert_allclose(s, expected, rtol=1e-10)

    def test_zero_acceptance_speedup_below_one(self) -> None:
        """alpha=0: only 1 token per step, but with draft overhead."""
        s = expected_speedup(alpha=0.0, draft_length=5, cost_ratio=0.1)
        assert s < 1.0  # Slower than no speculation

    def test_speedup_increases_with_alpha(self) -> None:
        alphas = np.linspace(0.1, 0.9, 5)
        speedups = [expected_speedup(a, draft_length=5) for a in alphas]
        assert all(speedups[i] < speedups[i + 1] for i in range(len(speedups) - 1))

    def test_speedup_positive(self) -> None:
        for alpha in [0.0, 0.5, 1.0]:
            s = expected_speedup(alpha, draft_length=3, cost_ratio=0.1)
            assert s > 0
