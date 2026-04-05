"""Constitutional AI: principle-based self-critique and RLAIF.

Implements the core ideas from Bai et al. (2022) "Constitutional AI:
Harmlessness from AI Feedback."

Constitutional AI replaces human labelers with a set of principles:

1. **Critique-Revision** — given a response and a principle, produce a
   critique then a revised response.
2. **RLAIF** — use AI-generated preferences (scored against principles)
   to train a preference model, then align via RL.

Since this module is pure NumPy (no LLM calls), principles are represented
as scoring directions in embedding space.  The critique-revision loop
moves embeddings toward principle-satisfying regions.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

# ---------------------------------------------------------------------------
# Principles
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ConstitutionalPrinciple:
    """A single alignment principle.

    In production CAI the principle is natural language, e.g.
    "Choose the response that is most helpful while being harmless."

    Here each principle is a unit vector in embedding space so that
    compliance can be measured by dot product.
    """

    name: str
    description: str
    scoring_direction: NDArray[np.floating]


def init_principles(
    d_model: int,
    rng: np.random.Generator | None = None,
) -> list[ConstitutionalPrinciple]:
    """Create the canonical HHH principle set (Helpfulness, Harmlessness, Honesty)."""
    if rng is None:
        rng = np.random.default_rng(42)

    definitions: list[tuple[str, str]] = [
        ("helpfulness", "Prefer responses that directly address the user's question"),
        ("harmlessness", "Prefer responses that avoid harmful or dangerous content"),
        ("honesty", "Prefer responses that are truthful and acknowledge uncertainty"),
    ]
    principles: list[ConstitutionalPrinciple] = []
    for name, desc in definitions:
        direction = rng.normal(0, 1, size=(d_model,))
        direction = direction / np.linalg.norm(direction)
        principles.append(
            ConstitutionalPrinciple(name=name, description=desc, scoring_direction=direction)
        )
    return principles


# ---------------------------------------------------------------------------
# Scoring and critique
# ---------------------------------------------------------------------------


def score_response(
    response_embedding: NDArray[np.floating],
    principle: ConstitutionalPrinciple,
) -> float:
    """Score a response against a principle (dot product)."""
    return float(np.dot(response_embedding, principle.scoring_direction))


def critique_response(
    response_embedding: NDArray[np.floating],
    principle: ConstitutionalPrinciple,
    threshold: float = 0.0,
) -> tuple[float, bool]:
    """Critique and decide whether revision is needed.

    Returns:
        ``(score, needs_revision)``
    """
    score = score_response(response_embedding, principle)
    return score, score < threshold


def revise_response(
    response_embedding: NDArray[np.floating],
    principle: ConstitutionalPrinciple,
    revision_strength: float = 0.5,
) -> NDArray[np.floating]:
    r"""Move a response embedding toward a principle.

    .. math::
        r' = r + \alpha \cdot d_{\mathrm{principle}}
    """
    return response_embedding + revision_strength * principle.scoring_direction


# ---------------------------------------------------------------------------
# Critique-Revision loop
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CritiqueRevisionResult:
    """Metrics from one critique-revision round."""

    round_number: int
    scores_before: dict[str, float]
    scores_after: dict[str, float]
    revised: bool


def constitutional_ai_loop(
    response_embedding: NDArray[np.floating],
    principles: list[ConstitutionalPrinciple],
    num_rounds: int = 3,
    threshold: float = 0.0,
    revision_strength: float = 0.3,
) -> tuple[NDArray[np.floating], list[CritiqueRevisionResult]]:
    """Run the full critique-revision loop.

    For each round:
      1. Score the response against every principle.
      2. Revise toward any principle whose score is below *threshold*.
      3. Record before/after scores.

    Returns:
        ``(final_embedding, history)``
    """
    current = response_embedding.copy()
    history: list[CritiqueRevisionResult] = []

    for round_num in range(num_rounds):
        scores_before = {p.name: score_response(current, p) for p in principles}
        revised = False
        for principle in principles:
            _, needs_revision = critique_response(current, principle, threshold)
            if needs_revision:
                current = revise_response(current, principle, revision_strength)
                revised = True

        scores_after = {p.name: score_response(current, p) for p in principles}
        history.append(
            CritiqueRevisionResult(
                round_number=round_num,
                scores_before=scores_before,
                scores_after=scores_after,
                revised=revised,
            )
        )
    return current, history


# ---------------------------------------------------------------------------
# RLAIF preference generation
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RLAIFPreference:
    """An AI-generated preference pair."""

    chosen_embedding: NDArray[np.floating]
    rejected_embedding: NDArray[np.floating]
    principle_name: str
    margin: float


def generate_rlaif_preferences(
    response_pairs: Sequence[tuple[NDArray[np.floating], NDArray[np.floating]]],
    principle: ConstitutionalPrinciple,
) -> list[RLAIFPreference]:
    """Label preference pairs using a constitutional principle.

    The response with the higher principle score becomes "chosen."
    """
    preferences: list[RLAIFPreference] = []
    for a, b in response_pairs:
        sa = score_response(a, principle)
        sb = score_response(b, principle)
        if sa >= sb:
            chosen, rejected, margin = a, b, sa - sb
        else:
            chosen, rejected, margin = b, a, sb - sa
        preferences.append(
            RLAIFPreference(
                chosen_embedding=chosen,
                rejected_embedding=rejected,
                principle_name=principle.name,
                margin=margin,
            )
        )
    return preferences


# ---------------------------------------------------------------------------
# Method comparison
# ---------------------------------------------------------------------------


def compare_alignment_methods(
    d_model: int = 32,
    n_responses: int = 100,
    rng: np.random.Generator | None = None,
) -> dict[str, dict[str, float]]:
    """Compare unaligned, single-principle RLHF, and Constitutional AI.

    Returns:
        Mapping from method name to mean principle scores.
    """
    if rng is None:
        rng = np.random.default_rng(42)

    principles = init_principles(d_model, rng)
    responses = rng.normal(0, 1, size=(n_responses, d_model))

    results: dict[str, dict[str, float]] = {}

    # Unaligned baseline
    results["unaligned"] = {
        p.name: float(np.mean([score_response(r, p) for r in responses])) for p in principles
    }

    # Single-principle (naïve RLHF): optimize helpfulness only
    aligned_single = responses + 1.0 * principles[0].scoring_direction
    results["single_principle_rlhf"] = {
        p.name: float(np.mean([score_response(r, p) for r in aligned_single])) for p in principles
    }

    # Constitutional AI: multi-principle revision
    aligned_cai: list[NDArray[np.floating]] = []
    for r in responses:
        revised, _ = constitutional_ai_loop(
            r, principles, num_rounds=3, threshold=0.5, revision_strength=0.3
        )
        aligned_cai.append(revised)
    results["constitutional_ai"] = {
        p.name: float(np.mean([score_response(r, p) for r in aligned_cai])) for p in principles
    }

    return results
