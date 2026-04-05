"""Mixture of Experts (MoE) from first principles.

Implements the sparse MoE architecture described in Shazeer et al. (2017)
and the Switch Transformer (Fedus et al., 2022).  MoE layers replace the
dense feed-forward network in a Transformer block with a set of N expert
networks, each receiving only a fraction of the tokens via a learned
routing function.

Mathematical Foundation
-----------------------
Given input token representation x, the MoE layer computes:

    y = Σ_i  g_i(x) · E_i(x)

where g_i(x) is the gating weight for expert i and E_i(x) is the output
of expert i.

**Top-k routing** (standard approach):
    h(x) = W_g · x          (gating logits)
    g(x) = TopK(softmax(h(x)), k)   (keep top-k, zero rest)

The gating weights are renormalized so that the selected experts' weights
sum to 1.

**Auxiliary load-balancing loss** (Fedus et al., 2022):
To prevent all tokens from being routed to the same few experts ("expert
collapse"), an auxiliary loss encourages uniform routing:

    L_aux = N · Σ_i f_i · p_i

where f_i = fraction of tokens routed to expert i and p_i = mean gating
probability assigned to expert i.  This is minimized when routing is
perfectly uniform (f_i = p_i = 1/N for all i).

References
----------
- Shazeer et al., "Outrageously Large Neural Networks: The Sparsely-Gated
  Mixture-of-Experts Layer" (ICLR 2017)
- Fedus et al., "Switch Transformers: Scaling to Trillion Parameter Models
  with Simple and Efficient Sparsity" (JMLR 2022)
- Jiang et al., "Mixtral of Experts" (2024) — production MoE in Mistral
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

import numpy as np

if TYPE_CHECKING:
    from numpy.typing import NDArray

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MoEConfig:
    """Hyperparameters for a Mixture-of-Experts layer."""

    num_experts: int
    top_k: int
    d_model: int
    d_ff: int
    aux_loss_weight: float = 0.01


# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ExpertParams:
    """Parameters for a single feed-forward expert."""

    w1: NDArray[np.floating]  # (d_model, d_ff)
    b1: NDArray[np.floating]  # (d_ff,)
    w2: NDArray[np.floating]  # (d_ff, d_model)
    b2: NDArray[np.floating]  # (d_model,)


@dataclass(frozen=True)
class MoEParams:
    """All parameters for a MoE layer."""

    gate_weights: NDArray[np.floating]  # (d_model, num_experts)
    experts: list[ExpertParams]


def init_moe_params(
    config: MoEConfig,
    rng: np.random.Generator | None = None,
) -> MoEParams:
    """Initialize MoE parameters with Xavier-like scaling.

    Args:
        config: MoE configuration.
        rng: NumPy random generator.

    Returns:
        Initialized parameters.
    """
    if rng is None:
        rng = np.random.default_rng(42)

    gate_scale = np.sqrt(2.0 / (config.d_model + config.num_experts))
    gate_w = rng.normal(0, gate_scale, (config.d_model, config.num_experts)).astype(np.float64)

    experts: list[ExpertParams] = []
    ff_scale = np.sqrt(2.0 / (config.d_model + config.d_ff))
    for _ in range(config.num_experts):
        experts.append(
            ExpertParams(
                w1=rng.normal(0, ff_scale, (config.d_model, config.d_ff)).astype(np.float64),
                b1=np.zeros(config.d_ff, dtype=np.float64),
                w2=rng.normal(0, ff_scale, (config.d_ff, config.d_model)).astype(np.float64),
                b2=np.zeros(config.d_model, dtype=np.float64),
            )
        )

    return MoEParams(gate_weights=gate_w, experts=experts)


# ---------------------------------------------------------------------------
# Gating
# ---------------------------------------------------------------------------


def _softmax_1d(x: NDArray[np.floating]) -> NDArray[np.floating]:
    """Stable softmax for a 1-D vector."""
    shifted = x - np.max(x)
    exp = np.exp(shifted)
    return cast("NDArray[np.floating]", exp / np.sum(exp))


def top_k_gating(
    x: NDArray[np.floating],
    gate_weights: NDArray[np.floating],
    k: int,
) -> tuple[NDArray[np.integer], NDArray[np.floating], NDArray[np.floating]]:
    r"""Compute top-k gating for a batch of tokens.

    For each token:
        1. Compute gating logits: ``h = x @ W_g``
        2. Apply softmax.
        3. Select top-k experts.
        4. Renormalize the selected weights to sum to 1.

    Args:
        x: Input tokens of shape ``(num_tokens, d_model)``.
        gate_weights: Gating projection of shape ``(d_model, num_experts)``.
        k: Number of experts to select per token.

    Returns:
        Tuple of:
            - ``selected_experts``: shape ``(num_tokens, k)`` — expert indices.
            - ``selected_weights``: shape ``(num_tokens, k)`` — renormalized weights.
            - ``full_probs``: shape ``(num_tokens, num_experts)`` — pre-selection
              softmax probabilities (used for the auxiliary loss).
    """
    num_tokens = x.shape[0]
    num_experts = gate_weights.shape[1]
    k = min(k, num_experts)

    logits = x @ gate_weights  # (num_tokens, num_experts)

    # Softmax per token
    full_probs = np.zeros_like(logits)
    for i in range(num_tokens):
        full_probs[i] = _softmax_1d(logits[i])

    # Top-k selection
    selected_experts = np.zeros((num_tokens, k), dtype=np.intp)
    selected_weights = np.zeros((num_tokens, k), dtype=np.float64)
    for i in range(num_tokens):
        top_indices = np.argpartition(full_probs[i], -k)[-k:]
        top_indices = top_indices[np.argsort(full_probs[i][top_indices])[::-1]]
        selected_experts[i] = top_indices
        raw_weights = full_probs[i][top_indices]
        selected_weights[i] = raw_weights / raw_weights.sum()

    return (
        cast("NDArray[np.integer]", selected_experts),
        cast("NDArray[np.floating]", selected_weights),
        cast("NDArray[np.floating]", full_probs),
    )


# ---------------------------------------------------------------------------
# Expert computation
# ---------------------------------------------------------------------------


def _expert_forward(
    x: NDArray[np.floating],
    params: ExpertParams,
) -> NDArray[np.floating]:
    """Forward pass through a single expert (ReLU FFN).

    Args:
        x: Input of shape ``(..., d_model)``.
        params: Expert parameters.

    Returns:
        Output of shape ``(..., d_model)``.
    """
    hidden = np.maximum(0, x @ params.w1 + params.b1)
    return cast("NDArray[np.floating]", hidden @ params.w2 + params.b2)


# ---------------------------------------------------------------------------
# Auxiliary load-balancing loss
# ---------------------------------------------------------------------------


def auxiliary_load_balancing_loss(
    selected_experts: NDArray[np.integer],
    full_probs: NDArray[np.floating],
    num_experts: int,
) -> float:
    r"""Switch Transformer auxiliary loss for load balancing.

    .. math::
        L_{\text{aux}} = N \sum_{i=1}^{N} f_i \cdot p_i

    where :math:`f_i` is the fraction of tokens routed to expert i and
    :math:`p_i` is the mean routing probability for expert i.

    Minimized when routing is perfectly uniform.

    Args:
        selected_experts: Shape ``(num_tokens, k)`` — chosen expert ids.
        full_probs: Shape ``(num_tokens, num_experts)`` — softmax probabilities.
        num_experts: Total number of experts.

    Returns:
        Scalar auxiliary loss.
    """
    num_tokens = full_probs.shape[0]

    # f_i: fraction of tokens routed to each expert
    f = np.zeros(num_experts, dtype=np.float64)
    for expert_id in selected_experts.ravel():
        f[expert_id] += 1
    f /= max(num_tokens * selected_experts.shape[1], 1)

    # p_i: mean routing probability per expert
    p = np.mean(full_probs, axis=0)

    return float(num_experts * np.sum(f * p))


# ---------------------------------------------------------------------------
# Full MoE forward pass
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MoEOutput:
    """Output of a MoE forward pass."""

    output: NDArray[np.floating]
    selected_experts: NDArray[np.integer]
    selected_weights: NDArray[np.floating]
    aux_loss: float
    expert_utilization: NDArray[np.floating]


def moe_forward(
    x: NDArray[np.floating],
    params: MoEParams,
    config: MoEConfig,
) -> MoEOutput:
    """Full Mixture-of-Experts forward pass.

    For each token:
    1. Compute gating weights via top-k routing.
    2. Send the token to the selected experts.
    3. Combine expert outputs weighted by gating weights.
    4. Compute auxiliary load-balancing loss.

    Args:
        x: Input of shape ``(num_tokens, d_model)``.
        params: MoE layer parameters.
        config: MoE hyperparameters.

    Returns:
        MoE output including combined representation and diagnostics.
    """
    num_tokens = x.shape[0]

    selected_experts, selected_weights, full_probs = top_k_gating(
        x, params.gate_weights, config.top_k
    )

    # Compute expert outputs and combine
    output = np.zeros_like(x)
    for i in range(num_tokens):
        for j in range(config.top_k):
            expert_idx = int(selected_experts[i, j])
            weight = float(selected_weights[i, j])
            expert_out = _expert_forward(x[i : i + 1], params.experts[expert_idx])
            output[i] += weight * expert_out[0]

    # Auxiliary loss
    aux_loss = auxiliary_load_balancing_loss(selected_experts, full_probs, config.num_experts)

    # Expert utilization: fraction of tokens routed to each expert
    utilization = np.zeros(config.num_experts, dtype=np.float64)
    for expert_id in selected_experts.ravel():
        utilization[expert_id] += 1
    utilization /= max(num_tokens * config.top_k, 1)

    return MoEOutput(
        output=cast("NDArray[np.floating]", output),
        selected_experts=selected_experts,
        selected_weights=selected_weights,
        aux_loss=aux_loss,
        expert_utilization=cast("NDArray[np.floating]", utilization),
    )
