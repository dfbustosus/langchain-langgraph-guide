"""Scaling laws for neural language models.

Implements the power-law relationships from Kaplan et al. (2020) and
Hoffmann et al. (2022, "Chinchilla") that govern how model performance
scales with parameter count, dataset size, and compute budget.

Mathematical Foundation
-----------------------
Kaplan scaling law (cross-entropy loss as a function of model size):

    L(N) = (N_c / N)^alpha_N

where N is the number of non-embedding parameters, N_c is a
characteristic scale, and alpha_N ~ 0.076 from the original paper.

The general form as a function of compute C:

    L(C) = (C_c / C)^alpha_C

Chinchilla scaling (compute-optimal allocation):
Given a compute budget C, the optimal model size N_opt and token
count D_opt satisfy:

    N_opt ∝ C^a
    D_opt ∝ C^b

with a ≈ 0.50, b ≈ 0.50 (roughly equal allocation).

Emergent abilities (Wei et al., 2022) appear as sharp phase transitions
when plotting capability vs log(compute).  We model these with a
sigmoid in log-space.

References
----------
- Kaplan et al., "Scaling Laws for Neural Language Models" (2020)
- Hoffmann et al., "Training Compute-Optimal Large Language Models" (2022)
- Wei et al., "Emergent Abilities of Large Language Models" (2022)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

import numpy as np

if TYPE_CHECKING:
    from numpy.typing import NDArray

# ---------------------------------------------------------------------------
# Power-law primitives
# ---------------------------------------------------------------------------


def power_law(
    x: NDArray[np.floating] | float,
    a: float,
    alpha: float,
) -> NDArray[np.floating]:
    r"""General power law: :math:`y = a \cdot x^{-\alpha}`.

    This is the functional form of all neural scaling laws.
    In log-log space it is a straight line with slope :math:`-\alpha`.

    Args:
        x: Independent variable (e.g. parameter count, token count, FLOPs).
        a: Scale coefficient.
        alpha: Exponent (positive → decreasing function).

    Returns:
        Power-law values, same shape as *x*.
    """
    arr = np.asarray(x, dtype=np.float64)
    return cast("NDArray[np.floating]", a * np.power(arr, -alpha))


# ---------------------------------------------------------------------------
# Kaplan scaling
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class KaplanCoefficients:
    r"""Coefficients for the Kaplan et al. three-variable scaling law.

    .. math::
        L(N, D) = \Bigl[\bigl(\frac{N_c}{N}\bigr)^{\alpha_N / \alpha_D}
                  + \frac{D_c}{D}\Bigr]^{\alpha_D}

    Default values are the empirical fits reported in Kaplan et al. (2020),
    Table 1.
    """

    alpha_n: float = 0.076
    alpha_d: float = 0.095
    n_c: float = 8.8e13
    d_c: float = 5.4e13


def kaplan_scaling_law(
    params: NDArray[np.floating] | float,
    tokens: NDArray[np.floating] | float,
    coeffs: KaplanCoefficients | None = None,
) -> NDArray[np.floating]:
    r"""Predicted loss from the Kaplan bivariate scaling law.

    .. math::
        L(N, D) = \Bigl[\bigl(\frac{N_c}{N}\bigr)^{\alpha_N/\alpha_D}
                  + \frac{D_c}{D}\Bigr]^{\alpha_D}

    Args:
        params: Non-embedding parameter count(s).
        tokens: Training token count(s).
        coeffs: Scaling-law coefficients (defaults to Kaplan 2020 fits).

    Returns:
        Predicted cross-entropy loss.
    """
    if coeffs is None:
        coeffs = KaplanCoefficients()
    n = np.asarray(params, dtype=np.float64)
    d = np.asarray(tokens, dtype=np.float64)
    exponent_ratio = coeffs.alpha_n / coeffs.alpha_d
    inner = np.power(coeffs.n_c / n, exponent_ratio) + coeffs.d_c / d
    return cast("NDArray[np.floating]", np.power(inner, coeffs.alpha_d))


# ---------------------------------------------------------------------------
# Chinchilla scaling
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ChinchillaCoefficients:
    r"""Coefficients for Chinchilla compute-optimal scaling.

    Parametric loss model from Hoffmann et al. (2022), Approach 3:

    .. math::
        L(N, D) = E + \frac{A}{N^\alpha} + \frac{B}{D^\beta}

    Defaults are from the paper's Table A3.
    """

    e: float = 1.69
    a: float = 406.4
    alpha: float = 0.34
    b: float = 410.7
    beta: float = 0.28


def chinchilla_scaling_law(
    params: NDArray[np.floating] | float,
    tokens: NDArray[np.floating] | float,
    coeffs: ChinchillaCoefficients | None = None,
) -> NDArray[np.floating]:
    r"""Predicted loss from the Chinchilla parametric model.

    .. math::
        \hat L(N, D) = E + \frac{A}{N^\alpha} + \frac{B}{D^\beta}

    Args:
        params: Non-embedding parameter count(s).
        tokens: Training token count(s).
        coeffs: Scaling-law coefficients (defaults to Hoffmann 2022 fits).

    Returns:
        Predicted cross-entropy loss.
    """
    if coeffs is None:
        coeffs = ChinchillaCoefficients()
    n = np.asarray(params, dtype=np.float64)
    d = np.asarray(tokens, dtype=np.float64)
    return cast(
        "NDArray[np.floating]",
        coeffs.e + coeffs.a * np.power(n, -coeffs.alpha) + coeffs.b * np.power(d, -coeffs.beta),
    )


# ---------------------------------------------------------------------------
# Compute-optimal allocation
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ComputeOptimalAllocation:
    """Result of compute-optimal allocation."""

    compute_budget: float
    optimal_params: float
    optimal_tokens: float
    predicted_loss: float
    tokens_per_param: float


def compute_optimal_allocation(
    compute_budget: float,
    coeffs: ChinchillaCoefficients | None = None,
) -> ComputeOptimalAllocation:
    r"""Compute-optimal :math:`(N^*, D^*)` for a given FLOPs budget.

    Under the approximation :math:`C \approx 6 N D` the Chinchilla loss
    is minimised when:

    .. math::
        N^* = G \cdot C^a, \quad D^* = \frac{C}{6 N^*}

    where :math:`a = \beta / (\alpha + \beta)` and
    :math:`G = \bigl(\frac{\alpha \cdot A}{6 \beta \cdot B}\bigr)^{1/(\alpha+\beta)}`.

    Args:
        compute_budget: Total training FLOPs.
        coeffs: Chinchilla coefficients.

    Returns:
        Optimal allocation with predicted loss.
    """
    if coeffs is None:
        coeffs = ChinchillaCoefficients()

    a_exp = coeffs.beta / (coeffs.alpha + coeffs.beta)
    scale = (coeffs.alpha * coeffs.a / (6.0 * coeffs.beta * coeffs.b)) ** (
        1.0 / (coeffs.alpha + coeffs.beta)
    )

    n_opt = scale * compute_budget**a_exp
    d_opt = compute_budget / (6.0 * n_opt)
    loss = float(chinchilla_scaling_law(n_opt, d_opt, coeffs))

    return ComputeOptimalAllocation(
        compute_budget=compute_budget,
        optimal_params=n_opt,
        optimal_tokens=d_opt,
        predicted_loss=loss,
        tokens_per_param=d_opt / n_opt,
    )


# ---------------------------------------------------------------------------
# Emergent abilities
# ---------------------------------------------------------------------------


def emergent_ability_curve(
    log_compute: NDArray[np.floating] | float,
    threshold: float = 23.0,
    steepness: float = 2.0,
) -> NDArray[np.floating]:
    r"""Sigmoid model for emergent abilities as a function of log-compute.

    .. math::
        P(\text{ability}) = \sigma\bigl(k \cdot (\log C - t)\bigr)

    Below the threshold the ability is near-zero; above it the ability
    appears rapidly — the hallmark "phase transition" of emergence.

    Args:
        log_compute: :math:`\log_{10}(\text{FLOPs})`.
        threshold: Log-compute at which 50% performance is reached.
        steepness: How sharp the transition is.

    Returns:
        Predicted capability score in [0, 1].
    """
    lc = np.asarray(log_compute, dtype=np.float64)
    return cast("NDArray[np.floating]", 1.0 / (1.0 + np.exp(-steepness * (lc - threshold))))


# ---------------------------------------------------------------------------
# Scaling-law fitting
# ---------------------------------------------------------------------------


def fit_scaling_law(
    x: NDArray[np.floating],
    y: NDArray[np.floating],
) -> tuple[float, float]:
    r"""Fit a power law :math:`y = a \, x^{-\alpha}` via OLS in log-log space.

    Taking logs:
        :math:`\ln y = \ln a - \alpha \ln x`

    This is a simple linear regression in :math:`(\ln x, \ln y)`.

    Args:
        x: Independent variable values (positive).
        y: Observed values (positive).

    Returns:
        ``(a, alpha)`` — scale coefficient and exponent.

    Raises:
        ValueError: If any values are non-positive.
    """
    if np.any(x <= 0) or np.any(y <= 0):
        raise ValueError("All values must be positive for power-law fitting")

    log_x = np.log(np.asarray(x, dtype=np.float64))
    log_y = np.log(np.asarray(y, dtype=np.float64))

    # OLS: log_y = intercept + slope * log_x
    # slope = -alpha, intercept = ln(a)
    n = len(log_x)
    mean_lx = float(np.mean(log_x))
    mean_ly = float(np.mean(log_y))
    cov_xy = float(np.sum((log_x - mean_lx) * (log_y - mean_ly))) / n
    var_x = float(np.sum((log_x - mean_lx) ** 2)) / n

    slope = cov_xy / var_x
    intercept = mean_ly - slope * mean_lx

    a = float(np.exp(intercept))
    alpha = -slope
    return a, alpha


# ---------------------------------------------------------------------------
# Convenience comparison
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ScalingComparison:
    """Side-by-side Kaplan vs Chinchilla predictions."""

    params: float
    tokens: float
    kaplan_loss: float
    chinchilla_loss: float


def compare_scaling_predictions(
    param_range: NDArray[np.floating],
    token_range: NDArray[np.floating],
) -> list[ScalingComparison]:
    """Compare Kaplan and Chinchilla predictions across a grid.

    Args:
        param_range: Parameter counts to evaluate.
        token_range: Token counts to evaluate (same length as *param_range*).

    Returns:
        List of comparison results for each (N, D) pair.
    """
    results: list[ScalingComparison] = []
    for n, d in zip(param_range, token_range, strict=True):
        kl = float(kaplan_scaling_law(n, d))
        cl = float(chinchilla_scaling_law(n, d))
        results.append(
            ScalingComparison(
                params=float(n),
                tokens=float(d),
                kaplan_loss=kl,
                chinchilla_loss=cl,
            )
        )
    return results
