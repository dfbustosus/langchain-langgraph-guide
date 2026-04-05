"""Speculative decoding from first principles.

Implements the speculative decoding algorithm described in Leviathan et al.
(2023) and Chen et al. (2023).  A small "draft" model proposes tokens that
are verified in parallel by the larger "target" model, yielding identical
output distributions while reducing wall-clock latency.

Mathematical Foundation
-----------------------
Speculative decoding works by exploiting the difference in cost between
generating tokens autoregressively and verifying them in parallel:

1. **Draft**: A small model M_q generates K candidate tokens autoregressively.
2. **Verify**: The large model M_p scores all K tokens in a single forward pass.
3. **Accept/Reject**: Token i is accepted with probability
   min(1, p(x_i) / q(x_i)), where p and q are the target and draft probabilities.
4. **Resample**: The first rejected token is resampled from an adjusted
   distribution max(0, p(x) - q(x)) (normalized).

Key guarantee: the final token distribution is *exactly* p(x), regardless
of the draft model quality.  Better draft models simply yield higher
acceptance rates and therefore greater speedup.

Expected speedup:
    S = (K * alpha) / (1 + K * c)
where alpha is the acceptance rate and c is the cost ratio of draft/target.

References
----------
- Leviathan et al., "Fast Inference from Transformers via Speculative
  Decoding" (ICML 2023)
- Chen et al., "Accelerating Large Language Model Decoding with Speculative
  Sampling" (2023)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from numpy.typing import NDArray

# ---------------------------------------------------------------------------
# Verification
# ---------------------------------------------------------------------------


def verify_draft_tokens(
    draft_probs: NDArray[np.floating],
    target_probs: NDArray[np.floating],
    draft_tokens: NDArray[np.integer],
    rng: np.random.Generator | None = None,
) -> tuple[int, NDArray[np.integer]]:
    r"""Verify draft tokens against the target model distribution.

    For each draft token :math:`x_i` at position i:
        - Compute acceptance probability: :math:`\min(1, p(x_i)/q(x_i))`
        - Draw :math:`u \sim \text{Uniform}(0, 1)`
        - Accept if :math:`u \le \min(1, p(x_i)/q(x_i))`
        - On first rejection: resample from :math:`\max(0, p - q)` / Z

    Args:
        draft_probs: Draft model probabilities. Shape ``(K, vocab_size)``.
        target_probs: Target model probabilities. Shape ``(K, vocab_size)``.
        draft_tokens: Token ids proposed by the draft model. Shape ``(K,)``.
        rng: NumPy random generator.

    Returns:
        Tuple of:
            - Number of accepted tokens (0 to K).
            - Final token sequence including accepted tokens and one
              resampled token if rejection occurred. Shape ``(n_accepted + 1,)``
              or ``(K,)`` if all accepted.
    """
    if rng is None:
        rng = np.random.default_rng()

    k = len(draft_tokens)
    accepted: list[int] = []

    for i in range(k):
        token = int(draft_tokens[i])
        q_prob = float(draft_probs[i, token])
        p_prob = float(target_probs[i, token])

        # Acceptance probability
        accept_prob = min(1.0, p_prob / q_prob) if q_prob > 0 else 1.0 if p_prob > 0 else 0.0

        u = float(rng.random())
        if u <= accept_prob:
            accepted.append(token)
        else:
            # Resample from max(0, p - q) / Z
            residual = np.maximum(0, target_probs[i] - draft_probs[i])
            z = residual.sum()
            resample_probs = residual / z if z > 0 else target_probs[i]
            resampled = int(rng.choice(len(resample_probs), p=resample_probs))
            accepted.append(resampled)
            return len(accepted) - 1, np.array(accepted, dtype=np.intp)

    return k, np.array(accepted, dtype=np.intp)


# ---------------------------------------------------------------------------
# Acceptance rate estimation
# ---------------------------------------------------------------------------


def acceptance_rate(
    draft_probs: NDArray[np.floating],
    target_probs: NDArray[np.floating],
) -> float:
    r"""Expected per-token acceptance rate.

    .. math::
        \alpha = \mathbb{E}_{x \sim q}\bigl[\min\bigl(1,\;\tfrac{p(x)}{q(x)}\bigr)\bigr]
               = \sum_x \min\bigl(p(x),\; q(x)\bigr)

    This equals 1 minus half the total variation distance between p and q.

    Args:
        draft_probs: Draft probabilities. Shape ``(vocab_size,)`` or
            ``(K, vocab_size)``.
        target_probs: Target probabilities, same shape.

    Returns:
        Mean acceptance rate across positions.
    """
    minima = np.minimum(draft_probs, target_probs)
    if draft_probs.ndim == 1:
        return float(np.sum(minima))
    return float(np.mean(np.sum(minima, axis=-1)))


# ---------------------------------------------------------------------------
# Full speculative decoding step
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SpeculativeResult:
    """Result of one speculative decoding round."""

    accepted_tokens: NDArray[np.integer]
    num_accepted: int
    draft_length: int
    acceptance_rate: float


def speculative_decode(
    draft_probs: NDArray[np.floating],
    target_probs: NDArray[np.floating],
    draft_tokens: NDArray[np.integer],
    rng: np.random.Generator | None = None,
) -> SpeculativeResult:
    """Execute one round of speculative decoding.

    Wraps :func:`verify_draft_tokens` with summary statistics.

    Args:
        draft_probs: Shape ``(K, vocab_size)``.
        target_probs: Shape ``(K, vocab_size)``.
        draft_tokens: Shape ``(K,)``.
        rng: NumPy random generator.

    Returns:
        Speculative decoding result with acceptance statistics.
    """
    if rng is None:
        rng = np.random.default_rng()

    k = len(draft_tokens)
    n_accepted, final_tokens = verify_draft_tokens(draft_probs, target_probs, draft_tokens, rng)
    alpha = acceptance_rate(draft_probs, target_probs)

    return SpeculativeResult(
        accepted_tokens=final_tokens,
        num_accepted=n_accepted,
        draft_length=k,
        acceptance_rate=alpha,
    )


# ---------------------------------------------------------------------------
# Speedup estimation
# ---------------------------------------------------------------------------


def expected_speedup(
    alpha: float,
    draft_length: int,
    cost_ratio: float = 0.1,
) -> float:
    r"""Estimate latency speedup from speculative decoding.

    With acceptance rate :math:`\alpha`, draft length K, and draft/target
    cost ratio c, the expected tokens generated per target forward pass is:

    .. math::
        \text{tokens per step} = \frac{1 - \alpha^{K+1}}{1 - \alpha}

    Speedup vs standard autoregressive decoding:

    .. math::
        S = \frac{\text{tokens per step}}{1 + K \cdot c}

    Args:
        alpha: Per-token acceptance rate (0 to 1).
        draft_length: Number of draft tokens (K).
        cost_ratio: Cost of one draft step relative to one target step.

    Returns:
        Estimated speedup factor.
    """
    if alpha >= 1.0:
        tokens_per_step = float(draft_length + 1)
    elif alpha <= 0.0:
        tokens_per_step = 1.0
    else:
        tokens_per_step = (1.0 - alpha ** (draft_length + 1)) / (1.0 - alpha)

    cost = 1.0 + draft_length * cost_ratio
    return tokens_per_step / cost
