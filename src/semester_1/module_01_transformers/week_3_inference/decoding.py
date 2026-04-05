"""Autoregressive decoding strategies from first principles.

Implements the decoding algorithms used during LLM inference:
greedy decoding, beam search, temperature-scaled sampling, top-k
filtering, and nucleus (top-p) sampling.

Mathematical Foundation
-----------------------
Given a language model that outputs logits z_t at each step t, the
probability of the next token is:

    P(x_t | x_{<t}) = softmax(z_t / T)

where T is the temperature.  Decoding strategies differ in how they
select x_t from this distribution:

- **Greedy**: x_t = argmax P(x_t | x_{<t})
- **Beam search**: maintain top-B partial sequences by cumulative log-prob
- **Temperature sampling**: sample from softmax(z / T)
- **Top-k**: zero out all but the top k logits, then sample
- **Nucleus (top-p)**: keep the smallest set of tokens whose cumulative
  probability ≥ p, then sample

Temperature effects:
    T → 0: converges to greedy (argmax)
    T = 1: standard sampling from the model distribution
    T → ∞: approaches uniform random

References
----------
- Holtzman et al., "The Curious Case of Neural Text Degeneration" (ICLR 2020)
  — introduces nucleus (top-p) sampling
- Vaswani et al., "Attention Is All You Need" (2017) — beam search for NMT
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

import numpy as np

if TYPE_CHECKING:
    from numpy.typing import NDArray

# ---------------------------------------------------------------------------
# Softmax / log-softmax utilities
# ---------------------------------------------------------------------------


def _softmax(logits: NDArray[np.floating]) -> NDArray[np.floating]:
    """Numerically stable softmax over the last axis."""
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return cast("NDArray[np.floating]", exp / np.sum(exp, axis=-1, keepdims=True))


def _log_softmax(logits: NDArray[np.floating]) -> NDArray[np.floating]:
    """Numerically stable log-softmax over the last axis."""
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    log_z = np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))
    return cast("NDArray[np.floating]", shifted - log_z)


# ---------------------------------------------------------------------------
# Greedy decoding
# ---------------------------------------------------------------------------


def greedy_decode(
    logits_sequence: NDArray[np.floating],
) -> NDArray[np.integer]:
    """Greedy decoding: choose the highest-probability token at each step.

    .. math::
        x_t = \\arg\\max_{v} \\; z_{t,v}

    This is deterministic and fast but can produce repetitive, degenerate
    text because it never explores lower-probability continuations.

    Args:
        logits_sequence: Logit matrix of shape ``(seq_len, vocab_size)``.

    Returns:
        Token ids of shape ``(seq_len,)``.
    """
    return cast("NDArray[np.integer]", np.argmax(logits_sequence, axis=-1))


# ---------------------------------------------------------------------------
# Temperature-scaled sampling
# ---------------------------------------------------------------------------


def sample_with_temperature(
    logits: NDArray[np.floating],
    temperature: float = 1.0,
    rng: np.random.Generator | None = None,
) -> int:
    r"""Sample a single token from temperature-scaled logits.

    .. math::
        P(x) = \frac{\exp(z_x / T)}{\sum_v \exp(z_v / T)}

    Args:
        logits: 1-D logit vector of shape ``(vocab_size,)``.
        temperature: Sampling temperature. Must be positive.
        rng: NumPy random generator.

    Returns:
        Sampled token id.

    Raises:
        ValueError: If temperature is not positive.
    """
    if temperature <= 0:
        raise ValueError(f"Temperature must be positive, got {temperature}")

    if rng is None:
        rng = np.random.default_rng()

    scaled = logits / temperature
    probs = _softmax(scaled)
    return int(rng.choice(len(probs), p=probs))


# ---------------------------------------------------------------------------
# Top-k sampling
# ---------------------------------------------------------------------------


def top_k_sample(
    logits: NDArray[np.floating],
    k: int,
    temperature: float = 1.0,
    rng: np.random.Generator | None = None,
) -> int:
    """Top-k sampling: restrict to the *k* highest-probability tokens.

    All logits outside the top-k are set to -inf before applying softmax,
    so they receive zero probability.

    Args:
        logits: 1-D logit vector of shape ``(vocab_size,)``.
        k: Number of top tokens to keep.
        temperature: Sampling temperature.
        rng: NumPy random generator.

    Returns:
        Sampled token id.

    Raises:
        ValueError: If k < 1 or temperature is not positive.
    """
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")
    if temperature <= 0:
        raise ValueError(f"Temperature must be positive, got {temperature}")

    if rng is None:
        rng = np.random.default_rng()

    k = min(k, len(logits))
    # Find the threshold: k-th largest value
    threshold = np.partition(logits, -k)[-k]
    filtered = np.where(logits >= threshold, logits, -np.inf)
    return sample_with_temperature(filtered, temperature, rng)


# ---------------------------------------------------------------------------
# Nucleus (top-p) sampling
# ---------------------------------------------------------------------------


def top_p_sample(
    logits: NDArray[np.floating],
    p: float = 0.9,
    temperature: float = 1.0,
    rng: np.random.Generator | None = None,
) -> int:
    r"""Nucleus (top-p) sampling (Holtzman et al., 2020).

    Selects the smallest set of tokens :math:`V_p` such that:

    .. math::
        \sum_{x \in V_p} P(x) \ge p

    This adapts the effective vocabulary size per step: when the model
    is confident, few tokens are kept; when uncertain, many are.

    Args:
        logits: 1-D logit vector of shape ``(vocab_size,)``.
        p: Cumulative probability threshold (0, 1].
        temperature: Sampling temperature.
        rng: NumPy random generator.

    Returns:
        Sampled token id.

    Raises:
        ValueError: If p not in (0, 1] or temperature is not positive.
    """
    if not 0 < p <= 1:
        raise ValueError(f"p must be in (0, 1], got {p}")
    if temperature <= 0:
        raise ValueError(f"Temperature must be positive, got {temperature}")

    if rng is None:
        rng = np.random.default_rng()

    scaled = logits / temperature
    probs = _softmax(scaled)

    # Sort descending
    sorted_indices = np.argsort(probs)[::-1]
    sorted_probs = probs[sorted_indices]
    cumulative = np.cumsum(sorted_probs)

    # Find the cutoff index: first index where cumulative >= p (with fp tolerance)
    cutoff_mask = cumulative >= p - 1e-9
    cutoff_idx = len(sorted_probs) if not np.any(cutoff_mask) else int(np.argmax(cutoff_mask)) + 1

    # Zero out tokens below the nucleus
    nucleus_indices = sorted_indices[:cutoff_idx]
    filtered = np.full_like(logits, -np.inf)
    filtered[nucleus_indices] = logits[nucleus_indices]

    return sample_with_temperature(filtered, temperature, rng)


# ---------------------------------------------------------------------------
# Beam search
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BeamHypothesis:
    """A partial hypothesis in beam search."""

    token_ids: list[int]
    log_prob: float


def beam_search(
    logits_fn: object,
    beam_width: int,
    max_steps: int,
    vocab_size: int,
    eos_token: int | None = None,
) -> list[BeamHypothesis]:
    r"""Beam search decoding.

    Maintains *beam_width* partial hypotheses at each step, expanding
    each by all vocabulary tokens and keeping only the top-scoring
    candidates by cumulative log-probability.

    Complexity per step: :math:`O(B \cdot V)` where B is beam width
    and V is vocabulary size.

    Args:
        logits_fn: Callable ``(token_ids: list[int]) -> NDArray`` that
            returns logits of shape ``(vocab_size,)`` for the next token
            given the sequence so far.
        beam_width: Number of beams (B).
        max_steps: Maximum decoding length.
        vocab_size: Size of the token vocabulary.
        eos_token: Optional end-of-sequence token id. A beam that produces
            this token is moved to the finished set.

    Returns:
        Top beam hypotheses sorted by log-probability (best first).
    """
    beams: list[BeamHypothesis] = [BeamHypothesis(token_ids=[], log_prob=0.0)]
    finished: list[BeamHypothesis] = []

    for _ in range(max_steps):
        candidates: list[BeamHypothesis] = []
        for beam in beams:
            logits: NDArray[np.floating] = logits_fn(beam.token_ids)  # type: ignore[operator]
            log_probs = _log_softmax(logits)

            for token_id in range(vocab_size):
                new_log_prob = beam.log_prob + float(log_probs[token_id])
                candidate = BeamHypothesis(
                    token_ids=[*beam.token_ids, token_id],
                    log_prob=new_log_prob,
                )
                if eos_token is not None and token_id == eos_token:
                    finished.append(candidate)
                else:
                    candidates.append(candidate)

        if not candidates:
            break

        # Keep top beam_width candidates
        candidates.sort(key=lambda h: h.log_prob, reverse=True)
        beams = candidates[:beam_width]

    # Combine finished and remaining beams
    all_hyps = finished + beams
    all_hyps.sort(key=lambda h: h.log_prob, reverse=True)
    return all_hyps[:beam_width]


# ---------------------------------------------------------------------------
# Decoding comparison utilities
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DecodingResult:
    """Result of running a decoding strategy."""

    strategy: str
    token_ids: list[int]
    log_prob: float
    num_unique_tokens: int


def compare_decoding_strategies(
    logits_sequence: NDArray[np.floating],
    k: int = 10,
    p: float = 0.9,
    temperature: float = 0.8,
    rng: np.random.Generator | None = None,
) -> list[DecodingResult]:
    """Run all decoding strategies on the same logit sequence.

    This is useful for side-by-side comparison in demos and lectures
    to illustrate how different strategies produce different behaviour.

    Args:
        logits_sequence: Shape ``(seq_len, vocab_size)``.
        k: Top-k parameter.
        p: Nucleus probability threshold.
        temperature: Sampling temperature.
        rng: NumPy random generator.

    Returns:
        List of results, one per strategy.
    """
    if rng is None:
        rng = np.random.default_rng(42)

    seq_len = logits_sequence.shape[0]
    results: list[DecodingResult] = []

    # Greedy
    greedy_ids = list(greedy_decode(logits_sequence).astype(int))
    greedy_log_probs = _log_softmax(logits_sequence)
    greedy_lp = sum(float(greedy_log_probs[t, greedy_ids[t]]) for t in range(seq_len))
    results.append(
        DecodingResult(
            strategy="greedy",
            token_ids=greedy_ids,
            log_prob=greedy_lp,
            num_unique_tokens=len(set(greedy_ids)),
        )
    )

    # Temperature sampling
    temp_ids: list[int] = []
    temp_lp = 0.0
    for t in range(seq_len):
        tid = sample_with_temperature(logits_sequence[t], temperature, rng)
        temp_ids.append(tid)
        temp_lp += float(_log_softmax(logits_sequence[t : t + 1])[0, tid])
    results.append(
        DecodingResult(
            strategy=f"temperature={temperature}",
            token_ids=temp_ids,
            log_prob=temp_lp,
            num_unique_tokens=len(set(temp_ids)),
        )
    )

    # Top-k
    topk_ids: list[int] = []
    topk_lp = 0.0
    for t in range(seq_len):
        tid = top_k_sample(logits_sequence[t], k, temperature, rng)
        topk_ids.append(tid)
        topk_lp += float(_log_softmax(logits_sequence[t : t + 1])[0, tid])
    results.append(
        DecodingResult(
            strategy=f"top_k={k}",
            token_ids=topk_ids,
            log_prob=topk_lp,
            num_unique_tokens=len(set(topk_ids)),
        )
    )

    # Nucleus (top-p)
    topp_ids: list[int] = []
    topp_lp = 0.0
    for t in range(seq_len):
        tid = top_p_sample(logits_sequence[t], p, temperature, rng)
        topp_ids.append(tid)
        topp_lp += float(_log_softmax(logits_sequence[t : t + 1])[0, tid])
    results.append(
        DecodingResult(
            strategy=f"top_p={p}",
            token_ids=topp_ids,
            log_prob=topp_lp,
            num_unique_tokens=len(set(topp_ids)),
        )
    )

    return results
