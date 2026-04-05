r"""Supervised Fine-Tuning (SFT) for instruction following.

Implements the second stage of the canonical LLM training pipeline:

1. Pre-training: next-token prediction on broad corpora
2. SFT: instruction-response supervision
3. Alignment: preference optimization (RLHF, DPO, Constitutional AI)

SFT differs from generic language modelling because the loss is applied only
to the assistant-response tokens, not to the instruction prompt tokens.
Given a concatenated sequence:

.. math::
    x = [p_1, \dots, p_P, r_1, \dots, r_R]

the autoregressive objective is:

.. math::
    \mathcal{L}_{\mathrm{SFT}} = -\frac{1}{R}
    \sum_{t=P}^{P+R-1} \log p_\theta(x_{t+1} \mid x_{\le t})

where the summation includes only targets belonging to the supervised
response span.  This masked objective teaches instruction following while
preserving the causal next-token training formulation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

import numpy as np

if TYPE_CHECKING:
    from numpy.typing import NDArray


@dataclass(frozen=True)
class InstructionExample:
    """One supervised instruction-response training example."""

    prompt_tokens: NDArray[np.integer]
    response_tokens: NDArray[np.integer]


@dataclass(frozen=True)
class SFTBatch:
    """Prepared tensors for supervised fine-tuning.

    Attributes:
        input_ids: Autoregressive inputs, shape ``(B, T)``.
        target_ids: Next-token targets, shape ``(B, T)``.
        response_mask: ``True`` where the target belongs to the response.
        attention_mask: ``True`` on non-padding positions.
    """

    input_ids: NDArray[np.integer]
    target_ids: NDArray[np.integer]
    response_mask: NDArray[np.bool_]
    attention_mask: NDArray[np.bool_]


def _to_int_vector(tokens: NDArray[np.integer]) -> NDArray[np.int64]:
    """Normalise token sequences to contiguous int64 vectors."""
    arr = np.asarray(tokens, dtype=np.int64).reshape(-1)
    return cast("NDArray[np.int64]", arr)


def build_sft_sequence(
    prompt_tokens: NDArray[np.integer],
    response_tokens: NDArray[np.integer],
    *,
    eos_token_id: int | None = None,
) -> tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.bool_]]:
    """Construct autoregressive inputs, targets, and the response mask.

    Args:
        prompt_tokens: Tokenised instruction and optional context.
        response_tokens: Tokenised assistant response.
        eos_token_id: Optional EOS token appended to the response target.

    Returns:
        Tuple ``(input_ids, target_ids, response_mask)``.

    Raises:
        ValueError: If prompt or response is empty.
    """
    prompt = _to_int_vector(prompt_tokens)
    response = _to_int_vector(response_tokens)

    if prompt.size == 0:
        raise ValueError("prompt_tokens must contain at least one token")
    if response.size == 0:
        raise ValueError("response_tokens must contain at least one token")

    full_sequence = np.concatenate([prompt, response])
    if eos_token_id is not None:
        full_sequence = np.concatenate([full_sequence, np.array([eos_token_id], dtype=np.int64)])

    input_ids = cast("NDArray[np.int64]", full_sequence[:-1])
    target_ids = cast("NDArray[np.int64]", full_sequence[1:])

    first_response_prediction = prompt.size - 1
    response_mask = np.arange(target_ids.size) >= first_response_prediction
    return input_ids, target_ids, response_mask


def prepare_sft_batch(
    examples: list[InstructionExample],
    *,
    pad_token_id: int = 0,
    eos_token_id: int | None = None,
) -> SFTBatch:
    """Convert variable-length instruction examples into padded batch tensors."""
    if not examples:
        raise ValueError("examples must not be empty")

    sequences = [
        build_sft_sequence(ex.prompt_tokens, ex.response_tokens, eos_token_id=eos_token_id)
        for ex in examples
    ]
    max_len = max(inp.size for inp, _, _ in sequences)
    batch_size = len(sequences)

    input_ids = np.full((batch_size, max_len), pad_token_id, dtype=np.int64)
    target_ids = np.full((batch_size, max_len), pad_token_id, dtype=np.int64)
    response_mask = np.zeros((batch_size, max_len), dtype=bool)
    attention_mask = np.zeros((batch_size, max_len), dtype=bool)

    for row, (inp, tgt, mask) in enumerate(sequences):
        seq_len = inp.size
        input_ids[row, :seq_len] = inp
        target_ids[row, :seq_len] = tgt
        response_mask[row, :seq_len] = mask
        attention_mask[row, :seq_len] = True

    return SFTBatch(
        input_ids=cast("NDArray[np.integer]", input_ids),
        target_ids=cast("NDArray[np.integer]", target_ids),
        response_mask=response_mask,
        attention_mask=attention_mask,
    )


def _active_mask(
    response_mask: NDArray[np.bool_],
    attention_mask: NDArray[np.bool_] | None,
) -> NDArray[np.bool_]:
    """Combine supervision and padding masks."""
    if attention_mask is None:
        return response_mask
    return response_mask & attention_mask


def sft_loss(
    logits: NDArray[np.floating],
    targets: NDArray[np.integer],
    response_mask: NDArray[np.bool_],
    attention_mask: NDArray[np.bool_] | None = None,
) -> float:
    r"""Masked cross-entropy loss for supervised fine-tuning.

    Args:
        logits: Shape ``(T, V)`` or ``(B, T, V)``.
        targets: Shape ``(T,)`` or ``(B, T)``.
        response_mask: Boolean mask selecting supervised response targets.
        attention_mask: Optional boolean mask selecting non-padding positions.

    Returns:
        Scalar mean SFT loss over active tokens.
    """
    squeeze = logits.ndim == 2
    if squeeze:
        logits = logits[np.newaxis, ...]
        targets = targets[np.newaxis, ...]
        response_mask = response_mask[np.newaxis, ...]
        if attention_mask is not None:
            attention_mask = attention_mask[np.newaxis, ...]

    active = _active_mask(response_mask, attention_mask)
    if not np.any(active):
        raise ValueError("at least one response token must be supervised")

    max_logits = np.max(logits, axis=-1, keepdims=True)
    shifted = logits - max_logits
    log_sum_exp = np.log(np.sum(np.exp(shifted), axis=-1))

    batch_size, seq_len = targets.shape
    batch_idx = np.arange(batch_size)[:, np.newaxis]
    seq_idx = np.arange(seq_len)[np.newaxis, :]
    target_logits = shifted[batch_idx, seq_idx, targets]
    log_probs = target_logits - log_sum_exp

    masked_log_probs = log_probs[active]
    return float(-np.mean(masked_log_probs))


def sft_token_accuracy(
    logits: NDArray[np.floating],
    targets: NDArray[np.integer],
    response_mask: NDArray[np.bool_],
    attention_mask: NDArray[np.bool_] | None = None,
) -> float:
    """Accuracy over supervised response tokens only."""
    squeeze = logits.ndim == 2
    if squeeze:
        logits = logits[np.newaxis, ...]
        targets = targets[np.newaxis, ...]
        response_mask = response_mask[np.newaxis, ...]
        if attention_mask is not None:
            attention_mask = attention_mask[np.newaxis, ...]

    active = _active_mask(response_mask, attention_mask)
    if not np.any(active):
        raise ValueError("at least one response token must be supervised")

    predictions = np.argmax(logits, axis=-1)
    correct = predictions[active] == targets[active]
    return float(np.mean(correct))


def simulate_sft_training(
    n_examples: int = 256,
    vocab_size: int = 32,
    num_steps: int = 60,
    learning_rate: float = 0.5,
    rng: np.random.Generator | None = None,
) -> dict[str, list[float]]:
    """Simulate SFT on a synthetic instruction-following task.

    The model is a conditional bigram table ``W[token_in, token_out]``.
    Only the final prompt token determines the first response token, which is
    sufficient to illustrate how masked response-only supervision improves
    instruction-following behaviour.
    """
    if rng is None:
        rng = np.random.default_rng(42)
    if vocab_size < 16:
        raise ValueError("vocab_size must be at least 16 for the synthetic task")

    n_classes = min(8, vocab_size - 8)
    class_tokens = np.arange(1, n_classes + 1, dtype=np.int64)
    response_tokens = ((class_tokens * 3 + 7) % (vocab_size - 1)) + 1

    examples: list[InstructionExample] = []
    sampled_classes = rng.choice(class_tokens, size=n_examples, replace=True)
    for class_token in sampled_classes:
        response_token = response_tokens[class_token - 1]
        prompt = np.array([0, class_token], dtype=np.int64)
        response = np.array([response_token], dtype=np.int64)
        examples.append(InstructionExample(prompt_tokens=prompt, response_tokens=response))

    batch = prepare_sft_batch(examples)
    table = rng.normal(0.0, 0.01, size=(vocab_size, vocab_size))
    history: dict[str, list[float]] = {"loss": [], "accuracy": []}

    active_inputs = batch.input_ids[batch.response_mask]
    active_targets = batch.target_ids[batch.response_mask]

    for _ in range(num_steps):
        logits = table[batch.input_ids]
        history["loss"].append(
            sft_loss(logits, batch.target_ids, batch.response_mask, batch.attention_mask)
        )
        history["accuracy"].append(
            sft_token_accuracy(logits, batch.target_ids, batch.response_mask, batch.attention_mask)
        )

        logits_active = table[active_inputs]
        logits_active = logits_active - np.max(logits_active, axis=-1, keepdims=True)
        probs = np.exp(logits_active)
        probs /= np.sum(probs, axis=-1, keepdims=True)

        grad = probs
        grad[np.arange(active_targets.size), active_targets] -= 1.0
        grad /= active_targets.size
        np.add.at(table, active_inputs, -learning_rate * grad)

    return history
