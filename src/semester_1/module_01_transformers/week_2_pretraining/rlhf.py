"""Reinforcement Learning from Human Feedback (RLHF).

Implements the core mathematics of the RLHF pipeline described in
Ouyang et al. (2022) "Training language models to follow instructions
with human feedback".

RLHF objective
--------------

.. math::
    \\max_{\\pi} \\; \\mathbb{E}\\bigl[
        r(y) - \\beta \\, \\mathrm{KL}(\\pi \\| \\pi_{\\mathrm{ref}})
    \\bigr]

Key components:
- KL divergence between policy and reference model
- PPO clipped surrogate objective
- Combined RLHF reward with KL penalty
"""

from dataclasses import dataclass
from typing import cast

import numpy as np
from numpy.typing import NDArray

# ---------------------------------------------------------------------------
# KL divergence
# ---------------------------------------------------------------------------


def kl_divergence_from_logprobs(
    policy_logprobs: NDArray[np.floating],
    reference_logprobs: NDArray[np.floating],
) -> NDArray[np.floating]:
    r"""Per-token KL divergence estimate.

    .. math::
        \widehat{\mathrm{KL}}_t = \log\pi(a_t|s_t) - \log\pi_{\mathrm{ref}}(a_t|s_t)

    This single-sample estimator is unbiased and used in practice.
    """
    return policy_logprobs - reference_logprobs


def kl_divergence_categorical(
    p_logits: NDArray[np.floating],
    q_logits: NDArray[np.floating],
) -> float:
    r"""Exact KL(P || Q) between two categorical distributions.

    .. math::
        \mathrm{KL}(P \| Q) = \sum_x P(x)\bigl[\log P(x) - \log Q(x)\bigr]
    """

    def _log_softmax(logits: NDArray[np.floating]) -> NDArray[np.floating]:
        shifted = logits - np.max(logits)
        return cast("NDArray[np.floating]", shifted - np.log(np.sum(np.exp(shifted))))

    log_p = _log_softmax(p_logits)
    log_q = _log_softmax(q_logits)
    p = np.exp(log_p)
    return float(np.sum(p * (log_p - log_q)))


# ---------------------------------------------------------------------------
# PPO
# ---------------------------------------------------------------------------


def ppo_clipped_objective(
    advantages: NDArray[np.floating],
    log_ratios: NDArray[np.floating],
    epsilon: float = 0.2,
) -> float:
    r"""PPO clipped surrogate objective.

    .. math::
        L^{\mathrm{CLIP}} = \mathbb{E}\bigl[
            \min\bigl(r(\theta) A,\;
            \mathrm{clip}(r(\theta), 1{-}\varepsilon, 1{+}\varepsilon) A\bigr)
        \bigr]

    where :math:`r(\theta) = \exp(\log\pi_\theta - \log\pi_{\mathrm{old}})`.
    """
    ratios = np.exp(log_ratios)
    clipped = np.clip(ratios, 1.0 - epsilon, 1.0 + epsilon)
    return float(np.mean(np.minimum(ratios * advantages, clipped * advantages)))


# ---------------------------------------------------------------------------
# RLHF reward
# ---------------------------------------------------------------------------


def rlhf_reward(
    reward_scores: NDArray[np.floating],
    kl_per_token: NDArray[np.floating],
    beta: float = 0.1,
) -> NDArray[np.floating]:
    r"""RLHF objective: reward minus KL penalty.

    .. math::
        R_{\mathrm{RLHF}} = r(y) - \beta \sum_t \mathrm{KL}_t
    """
    return cast("NDArray[np.floating]", reward_scores - beta * np.sum(kl_per_token, axis=-1))


# ---------------------------------------------------------------------------
# Config / result dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RLHFConfig:
    """Hyperparameters for RLHF training."""

    beta: float = 0.1
    ppo_epsilon: float = 0.2
    gamma: float = 1.0
    lam: float = 0.95
    learning_rate: float = 1e-5
    num_ppo_epochs: int = 4
    batch_size: int = 64


@dataclass(frozen=True)
class RLHFStepResult:
    """Metrics from one RLHF training step."""

    mean_reward: float
    mean_kl: float
    mean_rlhf_reward: float
    ppo_objective: float
    mean_advantage: float


# ---------------------------------------------------------------------------
# Simulation
# ---------------------------------------------------------------------------


def simulate_rlhf_step(
    policy_logprobs: NDArray[np.floating],
    reference_logprobs: NDArray[np.floating],
    rewards: NDArray[np.floating],
    old_policy_logprobs: NDArray[np.floating],
    config: RLHFConfig | None = None,
) -> RLHFStepResult:
    """Simulate one full RLHF training step.

    Mathematical flow:
    1. Compute per-token KL(π || π_ref)
    2. Subtract KL penalty from reward → modified reward
    3. Compute advantages (reward - baseline)
    4. Compute PPO clipped objective

    Args:
        policy_logprobs: Current π log-probs.  Shape ``(batch, seq_len)``.
        reference_logprobs: Reference π_ref.   Shape ``(batch, seq_len)``.
        rewards: Raw reward scores.             Shape ``(batch,)``.
        old_policy_logprobs: Collection-time π. Shape ``(batch, seq_len)``.
        config: RLHF hyperparameters.
    """
    if config is None:
        config = RLHFConfig()

    kl = kl_divergence_from_logprobs(policy_logprobs, reference_logprobs)
    modified = rlhf_reward(rewards, kl, beta=config.beta)

    baseline = float(np.mean(modified))
    advantages = modified - baseline

    seq_log_ratios = np.sum(policy_logprobs - old_policy_logprobs, axis=-1)
    ppo_obj = ppo_clipped_objective(advantages, seq_log_ratios, config.ppo_epsilon)

    return RLHFStepResult(
        mean_reward=float(np.mean(rewards)),
        mean_kl=float(np.mean(np.sum(kl, axis=-1))),
        mean_rlhf_reward=float(np.mean(modified)),
        ppo_objective=ppo_obj,
        mean_advantage=float(np.mean(advantages)),
    )


def demonstrate_kl_penalty_effect(
    beta_values: NDArray[np.floating] | None = None,
    n_samples: int = 100,
    rng: np.random.Generator | None = None,
) -> dict[str, NDArray[np.floating]]:
    """Show how β controls the reward-KL trade-off.

    Returns:
        ``{'beta_values', 'mean_rlhf_reward', 'mean_kl'}``
    """
    if rng is None:
        rng = np.random.default_rng(42)
    if beta_values is None:
        beta_values = np.array([0.0, 0.01, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0])

    seq_len = 20
    ref_lp = rng.normal(-3.0, 0.5, size=(n_samples, seq_len))
    pol_lp = ref_lp + rng.exponential(0.3, size=(n_samples, seq_len))
    rewards = rng.normal(1.0, 0.3, size=(n_samples,))

    rlhf_rewards: list[float] = []
    kls: list[float] = []
    for beta in beta_values:
        kl = kl_divergence_from_logprobs(pol_lp, ref_lp)
        modified = rlhf_reward(rewards, kl, beta=float(beta))
        rlhf_rewards.append(float(np.mean(modified)))
        kls.append(float(np.mean(np.sum(kl, axis=-1))))

    return {
        "beta_values": np.asarray(beta_values, dtype=np.float64),
        "mean_rlhf_reward": np.array(rlhf_rewards),
        "mean_kl": np.array(kls),
    }
