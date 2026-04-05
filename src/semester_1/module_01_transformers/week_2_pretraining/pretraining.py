"""Pre-training objectives, learning-rate schedules, and compute estimation.

Implements the fundamental mathematics of LLM pre-training:
- Cross-entropy loss for next-token prediction
- Perplexity as the exponential of cross-entropy
- Learning-rate schedules (linear warmup + cosine decay)
- Training compute estimation (Kaplan et al., 2020)
- Chinchilla-optimal scaling (Hoffmann et al., 2022)

All computations are pure NumPy with no autograd dependency.
"""

from dataclasses import dataclass
from typing import cast

import numpy as np
from numpy.typing import NDArray

# ---------------------------------------------------------------------------
# Loss functions
# ---------------------------------------------------------------------------


def cross_entropy_loss(
    logits: NDArray[np.floating],
    targets: NDArray[np.integer],
) -> float:
    r"""Numerically-stable cross-entropy for next-token prediction.

    .. math::
        \mathcal{L} = -\frac{1}{N}\sum_{i} \bigl[
            z_{i,t_i} - \log\sum_j e^{z_{i,j}}
        \bigr]

    Uses the log-sum-exp trick: subtract ``max(z)`` before exponentiation.

    Args:
        logits: Raw model outputs.
            Shape ``(seq_len, vocab_size)`` or ``(batch, seq_len, vocab_size)``.
        targets: Integer token ids.
            Shape ``(seq_len,)`` or ``(batch, seq_len)``.

    Returns:
        Scalar mean cross-entropy loss.
    """
    if logits.ndim == 2:
        logits = logits[np.newaxis, ...]
        targets = targets[np.newaxis, ...]

    batch_size, seq_len, _ = logits.shape

    # Stable log-softmax
    max_logits = np.max(logits, axis=-1, keepdims=True)
    shifted = logits - max_logits
    log_sum_exp = np.log(np.sum(np.exp(shifted), axis=-1))  # (B, T)

    batch_idx = np.arange(batch_size)[:, np.newaxis]
    seq_idx = np.arange(seq_len)[np.newaxis, :]
    target_logits = shifted[batch_idx, seq_idx, targets]  # (B, T)

    log_probs = target_logits - log_sum_exp
    return float(-np.mean(log_probs))


def perplexity(loss: float) -> float:
    r"""Perplexity from cross-entropy loss.

    .. math::
        \mathrm{PPL} = e^{\mathcal{L}}

    Interpretation: the model is as uncertain as a uniform distribution
    over PPL candidates at each position.
    """
    return float(np.exp(loss))


def log_probs_from_logits(
    logits: NDArray[np.floating],
    targets: NDArray[np.integer],
) -> NDArray[np.floating]:
    """Per-token log-probabilities at target indices.

    Used downstream by DPO and RLHF for policy log-probability
    computations.

    Args:
        logits: Shape ``(seq_len, vocab)`` or ``(batch, seq_len, vocab)``.
        targets: Shape ``(seq_len,)`` or ``(batch, seq_len)``.

    Returns:
        Log-probabilities at target positions, same leading shape as *targets*.
    """
    squeeze = logits.ndim == 2
    if squeeze:
        logits = logits[np.newaxis, ...]
        targets = targets[np.newaxis, ...]

    batch_size, seq_len, _ = logits.shape
    max_logits = np.max(logits, axis=-1, keepdims=True)
    shifted = logits - max_logits
    log_sum_exp = np.log(np.sum(np.exp(shifted), axis=-1))

    batch_idx = np.arange(batch_size)[:, np.newaxis]
    seq_idx = np.arange(seq_len)[np.newaxis, :]
    target_logits = shifted[batch_idx, seq_idx, targets]

    result = target_logits - log_sum_exp
    return cast("NDArray[np.floating]", result.squeeze(0) if squeeze else result)


# ---------------------------------------------------------------------------
# Learning-rate schedule
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LRScheduleConfig:
    """Configuration for warmup-then-cosine-decay schedule."""

    max_lr: float
    min_lr: float
    warmup_steps: int
    total_steps: int


def warmup_cosine_schedule(step: int, config: LRScheduleConfig) -> float:
    r"""Learning rate at *step* using linear warmup + cosine decay.

    Phase 1 (warmup):

    .. math::
        \mathrm{lr}(t) = \mathrm{max\_lr} \cdot \frac{t}{T_w}

    Phase 2 (decay):

    .. math::
        \mathrm{lr}(t) = \mathrm{min\_lr}
        + \tfrac12(\mathrm{max\_lr} - \mathrm{min\_lr})
        \bigl(1 + \cos(\pi \cdot p)\bigr)

    where :math:`p = (t - T_w)/(T - T_w)`.
    """
    if step < config.warmup_steps:
        return config.max_lr * (step / config.warmup_steps)
    if step >= config.total_steps:
        return config.min_lr
    progress = (step - config.warmup_steps) / (config.total_steps - config.warmup_steps)
    return float(
        config.min_lr + 0.5 * (config.max_lr - config.min_lr) * (1.0 + np.cos(np.pi * progress))
    )


# ---------------------------------------------------------------------------
# Compute estimation
# ---------------------------------------------------------------------------


def estimate_training_flops(
    num_params: int,
    num_tokens: int,
    factor: int = 6,
) -> float:
    r"""Estimate total training FLOPs.

    Standard approximation (Kaplan et al., 2020):

    .. math::
        C \approx 6 N D

    where *N* = parameters, *D* = tokens, and the factor 6 accounts for
    forward (2) + backward (4) passes.
    """
    return float(factor) * num_params * num_tokens


def estimate_gpu_hours(
    total_flops: float,
    gpu_tflops: float = 312.0,
    utilization: float = 0.4,
) -> float:
    """Convert total FLOPs to GPU-hours.

    Args:
        total_flops: Total training FLOPs.
        gpu_tflops: Peak GPU throughput in TFLOPS (default: A100 BF16).
        utilization: Model FLOPs utilization (MFU), typically 0.3-0.5.
    """
    effective_flops_per_sec = gpu_tflops * utilization * 1e12
    return total_flops / effective_flops_per_sec / 3600.0


@dataclass(frozen=True)
class ChinchillaEstimate:
    """Chinchilla-optimal allocation for a compute budget."""

    optimal_params: float
    optimal_tokens: float
    total_flops: float
    tokens_per_param: float


def chinchilla_optimal(
    compute_budget_flops: float,
    tokens_per_param_ratio: float = 20.0,
) -> ChinchillaEstimate:
    r"""Compute-optimal model size and data for a given FLOPs budget.

    Hoffmann et al. (2022) showed:

    .. math::
        C = 6 N D, \quad D \approx 20 N

    Substituting:

    .. math::
        N^* = \sqrt{\frac{C}{6 \cdot 20}} = \sqrt{\frac{C}{120}}
    """
    n = np.sqrt(compute_budget_flops / (6.0 * tokens_per_param_ratio))
    d = tokens_per_param_ratio * n
    return ChinchillaEstimate(
        optimal_params=float(n),
        optimal_tokens=float(d),
        total_flops=compute_budget_flops,
        tokens_per_param=tokens_per_param_ratio,
    )


# ---------------------------------------------------------------------------
# Model comparison
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ComputeComparison:
    """Training-cost comparison for a known model."""

    model_name: str
    params_billions: float
    tokens_trillions: float
    estimated_flops: float
    estimated_gpu_hours_a100: float
    chinchilla_optimal_params: float
    chinchilla_optimal_tokens: float
    is_over_trained: bool


def compare_known_models() -> list[ComputeComparison]:
    """Compare training compute for well-known models."""
    models: list[tuple[str, float, float]] = [
        ("GPT-3", 175, 0.3),
        ("Chinchilla", 70, 1.4),
        ("LLaMA-2 70B", 70, 2.0),
        ("LLaMA-3 70B", 70, 15.0),
        ("Mistral 7B", 7, 8.0),
    ]
    results: list[ComputeComparison] = []
    for name, params_b, tokens_t in models:
        params = params_b * 1e9
        tokens = tokens_t * 1e12
        flops = estimate_training_flops(int(params), int(tokens))
        gpu_h = estimate_gpu_hours(flops)
        chin = chinchilla_optimal(flops)
        results.append(
            ComputeComparison(
                model_name=name,
                params_billions=params_b,
                tokens_trillions=tokens_t,
                estimated_flops=flops,
                estimated_gpu_hours_a100=gpu_h,
                chinchilla_optimal_params=chin.optimal_params,
                chinchilla_optimal_tokens=chin.optimal_tokens,
                is_over_trained=tokens > chin.optimal_tokens,
            )
        )
    return results
