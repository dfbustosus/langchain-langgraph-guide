"""Direct Preference Optimization (DPO).

Implements Rafailov et al. (2023) — "Direct Preference Optimization:
Your Language Model is Secretly a Reward Model."

Key insight
-----------
The optimal policy under the RLHF KL-constrained objective has a
closed-form relationship to the reward:

.. math::
    r(y) = \\beta \\log\\frac{\\pi^*(y)}{\\pi_{\\mathrm{ref}}(y)}
           + \\beta \\log Z

Substituting into the Bradley-Terry loss eliminates the explicit
reward model:

.. math::
    \\mathcal{L}_{\\mathrm{DPO}} = -\\mathbb{E}\\Bigl[
        \\log\\sigma\\bigl(
            \\beta\\bigl(
                \\log\\frac{\\pi_\\theta(y_w)}{\\pi_{\\mathrm{ref}}(y_w)}
              - \\log\\frac{\\pi_\\theta(y_l)}{\\pi_{\\mathrm{ref}}(y_l)}
            \\bigr)
        \\bigr)
    \\Bigr]
"""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

# ---------------------------------------------------------------------------
# Core DPO functions
# ---------------------------------------------------------------------------


def dpo_loss(
    policy_logprob_chosen: NDArray[np.floating],
    policy_logprob_rejected: NDArray[np.floating],
    ref_logprob_chosen: NDArray[np.floating],
    ref_logprob_rejected: NDArray[np.floating],
    beta: float = 0.1,
) -> float:
    r"""DPO training loss.

    .. math::
        \mathcal{L} = -\mathbb{E}\bigl[
            \log\sigma\bigl(\beta\,\delta\bigr)
        \bigr]

    where
    :math:`\delta = \log\frac{\pi_\theta(y_w)}{\pi_{\mathrm{ref}}(y_w)}
                   - \log\frac{\pi_\theta(y_l)}{\pi_{\mathrm{ref}}(y_l)}`.

    All log-probabilities are **sequence-level** (summed over tokens).

    Args:
        policy_logprob_chosen: Shape ``(N,)``.
        policy_logprob_rejected: Shape ``(N,)``.
        ref_logprob_chosen: Shape ``(N,)``.
        ref_logprob_rejected: Shape ``(N,)``.
        beta: Temperature controlling deviation from reference.

    Returns:
        Scalar DPO loss.
    """
    logits = beta * (
        (policy_logprob_chosen - ref_logprob_chosen)
        - (policy_logprob_rejected - ref_logprob_rejected)
    )
    # -log sigma(x) = log(1 + e^{-x}) = softplus(-x)
    return float(np.mean(np.logaddexp(0.0, -logits)))


def dpo_implicit_reward(
    policy_logprob: NDArray[np.floating],
    ref_logprob: NDArray[np.floating],
    beta: float = 0.1,
) -> NDArray[np.floating]:
    r"""Implicit reward extracted from a DPO-trained policy.

    .. math::
        \hat r(y) = \beta\bigl(\log\pi_\theta(y) - \log\pi_{\mathrm{ref}}(y)\bigr)
    """
    return beta * (policy_logprob - ref_logprob)


def dpo_gradient_coefficient(
    policy_logprob_chosen: NDArray[np.floating],
    policy_logprob_rejected: NDArray[np.floating],
    ref_logprob_chosen: NDArray[np.floating],
    ref_logprob_rejected: NDArray[np.floating],
    beta: float = 0.1,
) -> NDArray[np.floating]:
    r"""Per-example gradient weight for DPO.

    .. math::
        w = \sigma\bigl(-\beta\,\delta\bigr)

    High *w* → the model currently ranks the pair *incorrectly*
    → receives a larger gradient update.

    Returns:
        Values in (0, 1).  Shape ``(N,)``.
    """
    delta = (policy_logprob_chosen - ref_logprob_chosen) - (
        policy_logprob_rejected - ref_logprob_rejected
    )
    neg_logits = -beta * delta
    return np.where(
        neg_logits >= 0,
        1.0 / (1.0 + np.exp(-neg_logits)),
        np.exp(neg_logits) / (1.0 + np.exp(neg_logits)),
    )


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DPOConfig:
    """DPO training configuration."""

    beta: float = 0.1
    learning_rate: float = 1e-6
    num_epochs: int = 1


@dataclass(frozen=True)
class DPOStepResult:
    """Metrics from a DPO evaluation pass."""

    loss: float
    mean_chosen_reward: float
    mean_rejected_reward: float
    accuracy: float
    mean_gradient_weight: float


def evaluate_dpo(
    policy_logprob_chosen: NDArray[np.floating],
    policy_logprob_rejected: NDArray[np.floating],
    ref_logprob_chosen: NDArray[np.floating],
    ref_logprob_rejected: NDArray[np.floating],
    beta: float = 0.1,
) -> DPOStepResult:
    """Compute all DPO diagnostics for a batch of preference pairs."""
    loss = dpo_loss(
        policy_logprob_chosen,
        policy_logprob_rejected,
        ref_logprob_chosen,
        ref_logprob_rejected,
        beta,
    )
    chosen_r = dpo_implicit_reward(policy_logprob_chosen, ref_logprob_chosen, beta)
    rejected_r = dpo_implicit_reward(policy_logprob_rejected, ref_logprob_rejected, beta)
    gw = dpo_gradient_coefficient(
        policy_logprob_chosen,
        policy_logprob_rejected,
        ref_logprob_chosen,
        ref_logprob_rejected,
        beta,
    )
    return DPOStepResult(
        loss=loss,
        mean_chosen_reward=float(np.mean(chosen_r)),
        mean_rejected_reward=float(np.mean(rejected_r)),
        accuracy=float(np.mean(chosen_r > rejected_r)),
        mean_gradient_weight=float(np.mean(gw)),
    )


# ---------------------------------------------------------------------------
# Simulation helpers
# ---------------------------------------------------------------------------


def simulate_dpo_training(
    n_pairs: int = 200,
    d_model: int = 16,
    beta: float = 0.1,
    num_steps: int = 50,
    learning_rate: float = 0.01,
    rng: np.random.Generator | None = None,
) -> dict[str, list[float]]:
    """Simulate DPO training with synthetic preference data.

    A linear "policy" learns to assign higher log-probability to
    preferred examples using the DPO gradient.

    Returns:
        ``{'loss', 'accuracy', 'chosen_reward', 'rejected_reward'}``
    """
    if rng is None:
        rng = np.random.default_rng(42)

    quality_dir = rng.normal(0, 1, size=(d_model,))
    quality_dir /= np.linalg.norm(quality_dir)

    chosen_embeds = rng.normal(0, 1, size=(n_pairs, d_model)) + 0.5 * quality_dir
    rejected_embeds = rng.normal(0, 1, size=(n_pairs, d_model)) - 0.5 * quality_dir

    ref_lp_chosen = -d_model * np.ones(n_pairs)
    ref_lp_rejected = -d_model * np.ones(n_pairs)

    w = rng.normal(0, 0.01, size=(d_model,))

    history: dict[str, list[float]] = {
        "loss": [],
        "accuracy": [],
        "chosen_reward": [],
        "rejected_reward": [],
    }

    for _ in range(num_steps):
        pol_chosen = chosen_embeds @ w
        pol_rejected = rejected_embeds @ w

        result = evaluate_dpo(pol_chosen, pol_rejected, ref_lp_chosen, ref_lp_rejected, beta)
        history["loss"].append(result.loss)
        history["accuracy"].append(result.accuracy)
        history["chosen_reward"].append(result.mean_chosen_reward)
        history["rejected_reward"].append(result.mean_rejected_reward)

        gw = dpo_gradient_coefficient(
            pol_chosen, pol_rejected, ref_lp_chosen, ref_lp_rejected, beta
        )
        grad = -beta * np.mean(gw[:, np.newaxis] * (chosen_embeds - rejected_embeds), axis=0)
        w -= learning_rate * grad

    return history


def compare_dpo_rlhf_equivalence(
    n_samples: int = 1000,
    beta: float = 0.1,
    rng: np.random.Generator | None = None,
) -> dict[str, float]:
    r"""Demonstrate DPO-RLHF equivalence.

    Under the optimal policy :math:`\pi^*`, the implicit DPO reward
    reproduces the true reward ranking exactly (up to a constant).

    Returns:
        ``{'ranking_agreement', 'n_pairs', 'beta'}``
    """
    if rng is None:
        rng = np.random.default_rng(42)

    true_rewards = rng.normal(0, 1, size=(n_samples,))
    optimal_logratios = true_rewards / beta

    idx1 = rng.integers(0, n_samples, size=(n_samples,))
    idx2 = rng.integers(0, n_samples, size=(n_samples,))

    true_pref = true_rewards[idx1] > true_rewards[idx2]

    implicit_1 = dpo_implicit_reward(optimal_logratios[idx1], np.zeros(n_samples), beta)
    implicit_2 = dpo_implicit_reward(optimal_logratios[idx2], np.zeros(n_samples), beta)
    dpo_pref = implicit_1 > implicit_2

    return {
        "ranking_agreement": float(np.mean(true_pref == dpo_pref)),
        "n_pairs": float(n_samples),
        "beta": beta,
    }
