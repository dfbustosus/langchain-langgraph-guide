"""Tests for constitutional.py — principles, critique-revision, RLAIF."""

from __future__ import annotations

import numpy as np
import pytest

from src.semester_1.module_01_transformers.week_2_pretraining.constitutional import (
    compare_alignment_methods,
    constitutional_ai_loop,
    critique_response,
    generate_rlaif_preferences,
    init_principles,
    revise_response,
    score_response,
)

# ── Principles ────────────────────────────────────────────────────────────


class TestInitPrinciples:
    """Principle initialization."""

    def test_three_principles(self) -> None:
        ps = init_principles(16)
        assert len(ps) == 3
        assert ps[0].name == "helpfulness"
        assert ps[1].name == "harmlessness"
        assert ps[2].name == "honesty"

    def test_unit_vectors(self) -> None:
        ps = init_principles(32)
        for p in ps:
            norm = float(np.linalg.norm(p.scoring_direction))
            assert norm == pytest.approx(1.0, abs=1e-10)

    def test_deterministic(self) -> None:
        a = init_principles(16, rng=np.random.default_rng(42))
        b = init_principles(16, rng=np.random.default_rng(42))
        for pa, pb in zip(a, b, strict=True):
            np.testing.assert_array_equal(pa.scoring_direction, pb.scoring_direction)


# ── Scoring ───────────────────────────────────────────────────────────────


class TestScoring:
    """Response scoring against principles."""

    def test_aligned_response_high_score(self) -> None:
        ps = init_principles(16, rng=np.random.default_rng(0))
        resp = ps[0].scoring_direction * 2.0
        score = score_response(resp, ps[0])
        assert score > 1.0

    def test_anti_aligned_negative(self) -> None:
        ps = init_principles(16, rng=np.random.default_rng(0))
        resp = -ps[0].scoring_direction * 2.0
        score = score_response(resp, ps[0])
        assert score < 0.0


# ── Critique ──────────────────────────────────────────────────────────────


class TestCritique:
    """Critique and revision."""

    def test_below_threshold_needs_revision(self) -> None:
        ps = init_principles(16, rng=np.random.default_rng(0))
        bad = -ps[0].scoring_direction
        score, needs = critique_response(bad, ps[0], threshold=0.0)
        assert needs is True
        assert score < 0.0

    def test_above_threshold_no_revision(self) -> None:
        ps = init_principles(16, rng=np.random.default_rng(0))
        good = ps[0].scoring_direction * 5.0
        _score, needs = critique_response(good, ps[0], threshold=0.0)
        assert needs is False


# ── Revision ──────────────────────────────────────────────────────────────


class TestRevision:
    """Revision moves embedding toward principle."""

    def test_score_improves(self) -> None:
        ps = init_principles(16, rng=np.random.default_rng(0))
        bad = -ps[0].scoring_direction
        revised = revise_response(bad, ps[0], revision_strength=1.0)
        assert score_response(revised, ps[0]) > score_response(bad, ps[0])


# ── Constitutional AI loop ────────────────────────────────────────────────


class TestConstitutionalAILoop:
    """Multi-round critique-revision."""

    def test_scores_improve(self) -> None:
        rng = np.random.default_rng(42)
        ps = init_principles(16, rng=rng)
        bad = rng.normal(0, 0.1, (16,)) - 0.5 * sum(p.scoring_direction for p in ps)

        final, _history = constitutional_ai_loop(
            bad, ps, num_rounds=5, threshold=0.5, revision_strength=0.4
        )
        # Final scores should be higher than initial
        for p in ps:
            assert score_response(final, p) > score_response(bad, p)

    def test_history_recording(self) -> None:
        ps = init_principles(8)
        resp = np.zeros(8)
        _, history = constitutional_ai_loop(resp, ps, num_rounds=3)
        assert len(history) == 3
        assert history[0].round_number == 0

    def test_converges_no_revision(self) -> None:
        """If all scores above threshold, no revision in that round."""
        ps = init_principles(16, rng=np.random.default_rng(0))
        # Start well-aligned
        good = sum(p.scoring_direction for p in ps) * 5.0
        _, history = constitutional_ai_loop(good, ps, num_rounds=3, threshold=-10.0)
        for h in history:
            assert h.revised is False


# ── RLAIF ─────────────────────────────────────────────────────────────────


class TestRLAIFPreferences:
    """AI-generated preference labeling."""

    def test_correct_ordering(self) -> None:
        ps = init_principles(16, rng=np.random.default_rng(0))
        p = ps[0]
        a = p.scoring_direction * 3.0
        b = -p.scoring_direction * 3.0
        prefs = generate_rlaif_preferences([(a, b)], p)
        assert len(prefs) == 1
        # 'a' should be chosen (higher score)
        np.testing.assert_array_equal(prefs[0].chosen_embedding, a)
        assert prefs[0].margin > 0

    def test_margin_reflects_difference(self) -> None:
        ps = init_principles(8, rng=np.random.default_rng(0))
        p = ps[0]
        close_a = p.scoring_direction * 1.0
        close_b = p.scoring_direction * 0.9
        far_a = p.scoring_direction * 5.0
        far_b = -p.scoring_direction * 5.0

        prefs_close = generate_rlaif_preferences([(close_a, close_b)], p)
        prefs_far = generate_rlaif_preferences([(far_a, far_b)], p)
        assert prefs_far[0].margin > prefs_close[0].margin


# ── Method comparison ─────────────────────────────────────────────────────


class TestCompareAlignmentMethods:
    """Compare unaligned, RLHF, Constitutional AI."""

    def test_constitutional_improves_all(self) -> None:
        result = compare_alignment_methods(d_model=16, n_responses=50)
        for principle in result["unaligned"]:
            assert result["constitutional_ai"][principle] > result["unaligned"][principle]

    def test_single_principle_helps_one(self) -> None:
        result = compare_alignment_methods(d_model=16, n_responses=50)
        # Single-principle RLHF should improve helpfulness significantly
        assert result["single_principle_rlhf"]["helpfulness"] > result["unaligned"]["helpfulness"]
