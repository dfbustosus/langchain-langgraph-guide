"""Reward modelling for RLHF.

Implements the Bradley-Terry preference model used to train reward models
from human feedback.  The reward model bridges human judgments and the
reinforcement-learning objective.

Key mathematical objects
------------------------
Bradley-Terry probability:
    P(y_w ≻ y_l) = sigma(r(y_w) - r(y_l))

Reward-model loss:
    L_RM = -E[log sigma(r(y_w) - r(y_l))]
"""

from dataclasses import dataclass
from typing import cast

import numpy as np
from numpy.typing import NDArray

# ---------------------------------------------------------------------------
# Sigmoid (numerically stable)
# ---------------------------------------------------------------------------


def sigmoid(x: NDArray[np.floating] | float) -> NDArray[np.floating] | float:
    r"""Numerically stable sigmoid.

    Uses :math:`\sigma(x) = e^x / (1 + e^x)` for *x* < 0 to avoid
    overflow in :math:`e^{-x}`.
    """
    arr = np.asarray(x, dtype=np.float64)
    result = np.where(
        arr >= 0,
        1.0 / (1.0 + np.exp(-arr)),
        np.exp(arr) / (1.0 + np.exp(arr)),
    )
    return float(result) if result.ndim == 0 else result


# ---------------------------------------------------------------------------
# Bradley-Terry preference model
# ---------------------------------------------------------------------------


def bradley_terry_probability(
    reward_chosen: NDArray[np.floating] | float,
    reward_rejected: NDArray[np.floating] | float,
) -> NDArray[np.floating] | float:
    r"""Probability that the chosen response is preferred.

    .. math::
        P(y_w \succ y_l) = \sigma\bigl(r(y_w) - r(y_l)\bigr)
    """
    return sigmoid(np.asarray(reward_chosen) - np.asarray(reward_rejected))


def reward_model_loss(
    rewards_chosen: NDArray[np.floating],
    rewards_rejected: NDArray[np.floating],
) -> float:
    r"""Negative log-likelihood of the Bradley-Terry model.

    .. math::
        \mathcal{L}_{RM} = -\mathbb{E}\bigl[
            \log\sigma(r(y_w) - r(y_l))
        \bigr]

    Numerically: :math:`-\log\sigma(x) = \log(1 + e^{-x})`.
    """
    diff = rewards_chosen - rewards_rejected
    losses = np.logaddexp(0.0, -diff)
    return float(np.mean(losses))


# ---------------------------------------------------------------------------
# Linear reward head
# ---------------------------------------------------------------------------


@dataclass
class RewardModelParams:
    """Simple linear reward head: r(x) = wᵀx + b."""

    weights: NDArray[np.floating]
    bias: float


def init_reward_model(
    d_model: int,
    rng: np.random.Generator | None = None,
) -> RewardModelParams:
    """Initialize a linear reward model with Kaiming-like scale."""
    if rng is None:
        rng = np.random.default_rng(42)
    scale = 1.0 / np.sqrt(d_model)
    return RewardModelParams(
        weights=rng.normal(0, scale, size=(d_model,)).astype(np.float64),
        bias=0.0,
    )


def compute_reward(
    hidden_states: NDArray[np.floating],
    params: RewardModelParams,
) -> NDArray[np.floating]:
    """Scalar reward from last-token hidden state.

    Args:
        hidden_states: ``(batch, seq_len, d_model)`` or ``(seq_len, d_model)``.
        params: Reward-model parameters.

    Returns:
        Scalar rewards — shape ``(batch,)`` or ``()``.
    """
    if hidden_states.ndim == 2:
        last_hidden = hidden_states[-1]
        return cast("NDArray[np.floating]", np.dot(last_hidden, params.weights) + params.bias)
    last_hidden = hidden_states[:, -1, :]
    return cast("NDArray[np.floating]", last_hidden @ params.weights + params.bias)


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------


def reward_model_gradient(
    hidden_chosen: NDArray[np.floating],
    hidden_rejected: NDArray[np.floating],
    params: RewardModelParams,
) -> tuple[NDArray[np.floating], float]:
    r"""Gradient of the reward-model loss for one preference pair.

    .. math::
        \frac{\partial \mathcal{L}}{\partial w}
            = -\bigl(1 - \sigma(\Delta r)\bigr)(h_w - h_l)

    Returns:
        ``(weight_grad, bias_grad)``
    """
    r_chosen = float(np.dot(hidden_chosen, params.weights) + params.bias)
    r_rejected = float(np.dot(hidden_rejected, params.weights) + params.bias)
    p_correct = float(sigmoid(r_chosen - r_rejected))
    coeff = p_correct - 1.0
    return coeff * (hidden_chosen - hidden_rejected), coeff


def train_reward_model(
    chosen_hidden: NDArray[np.floating],
    rejected_hidden: NDArray[np.floating],
    d_model: int,
    learning_rate: float = 0.01,
    num_epochs: int = 100,
    rng: np.random.Generator | None = None,
) -> tuple[RewardModelParams, list[float]]:
    """Train a linear reward model on preference pairs using SGD.

    Returns:
        ``(trained_params, loss_history)``
    """
    params = init_reward_model(d_model, rng)
    n = chosen_hidden.shape[0]
    losses: list[float] = []

    for _ in range(num_epochs):
        total_w_grad = np.zeros_like(params.weights)
        total_b_grad = 0.0
        for i in range(n):
            w_grad, b_grad = reward_model_gradient(chosen_hidden[i], rejected_hidden[i], params)
            total_w_grad += w_grad
            total_b_grad += b_grad
        total_w_grad /= n
        total_b_grad /= n

        params = RewardModelParams(
            weights=params.weights - learning_rate * total_w_grad,
            bias=params.bias - learning_rate * total_b_grad,
        )

        r_chosen = compute_reward(chosen_hidden[:, np.newaxis, :], params)
        r_rejected = compute_reward(rejected_hidden[:, np.newaxis, :], params)
        losses.append(reward_model_loss(r_chosen, r_rejected))

    return params, losses


# ---------------------------------------------------------------------------
# Reward hacking demonstration
# ---------------------------------------------------------------------------


def demonstrate_reward_hacking(
    d_model: int = 16,
    n_samples: int = 50,
    rng: np.random.Generator | None = None,
) -> dict[str, NDArray[np.floating]]:
    """Show that over-optimizing a proxy reward degrades true quality.

    As optimization pressure increases the proxy score rises linearly
    but a quadratic penalty on deviation from the data manifold causes
    true quality to decrease — the classic reward-hacking failure mode.

    Returns:
        ``{'optimization_pressure', 'reward_model_score', 'true_quality'}``
    """
    if rng is None:
        rng = np.random.default_rng(42)

    true_direction = rng.normal(0, 1, size=(d_model,))
    true_direction /= np.linalg.norm(true_direction)

    noise = rng.normal(0, 0.3, size=(d_model,))
    proxy_direction = true_direction + noise
    proxy_direction /= np.linalg.norm(proxy_direction)

    pressures = np.linspace(0, 5, n_samples)
    base_point = rng.normal(0, 0.1, size=(d_model,))

    reward_scores: list[float] = []
    true_scores: list[float] = []
    for p in pressures:
        point = base_point + p * proxy_direction
        reward_scores.append(float(np.dot(point, proxy_direction)))
        true_scores.append(float(np.dot(point, true_direction)) - 0.1 * p**2)

    return {
        "optimization_pressure": pressures,
        "reward_model_score": np.array(reward_scores),
        "true_quality": np.array(true_scores),
    }
