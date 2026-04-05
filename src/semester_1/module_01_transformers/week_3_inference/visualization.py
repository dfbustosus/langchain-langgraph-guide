"""Visualization utilities for Week 3: Scaling Laws, Tokenization & Inference.

Plotting functions for scaling law curves, emergent abilities, BPE merge
progression, decoding strategy comparison, MoE expert utilization, and
speculative decoding acceptance.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

if TYPE_CHECKING:
    from matplotlib.figure import Figure
    from numpy.typing import NDArray


# ---------------------------------------------------------------------------
# 1. Scaling laws
# ---------------------------------------------------------------------------


def plot_scaling_laws(
    param_range: NDArray[np.floating],
    kaplan_losses: NDArray[np.floating],
    chinchilla_losses: NDArray[np.floating],
    *,
    title: str = "Kaplan vs Chinchilla Scaling Laws",
) -> Figure:
    """Log-log plot of loss vs parameter count for both scaling laws."""
    fig, ax = plt.subplots(figsize=(8, 5), constrained_layout=True)
    ax.loglog(param_range, kaplan_losses, "o-", color="#2196F3", label="Kaplan (2020)")
    ax.loglog(param_range, chinchilla_losses, "s-", color="#FF5722", label="Chinchilla (2022)")
    ax.set_xlabel("Parameters (N)")
    ax.set_ylabel("Loss")
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3, which="both")
    return fig


# ---------------------------------------------------------------------------
# 2. Emergent abilities
# ---------------------------------------------------------------------------


def plot_emergent_abilities(
    log_compute: NDArray[np.floating],
    abilities: dict[str, NDArray[np.floating]],
    *,
    title: str = "Emergent Abilities vs Compute",
) -> Figure:
    """Plot sigmoid emergence curves for multiple abilities."""
    fig, ax = plt.subplots(figsize=(8, 5), constrained_layout=True)
    colors = ["#4CAF50", "#2196F3", "#FF9800", "#9C27B0", "#F44336"]
    for (name, curve), color in zip(abilities.items(), colors, strict=False):
        ax.plot(log_compute, curve, linewidth=2, color=color, label=name)
    ax.set_xlabel("log₁₀(FLOPs)")
    ax.set_ylabel("Capability Score")
    ax.set_title(title)
    ax.legend()
    ax.set_ylim(-0.05, 1.05)
    ax.grid(True, alpha=0.3)
    return fig


# ---------------------------------------------------------------------------
# 3. BPE merge progression
# ---------------------------------------------------------------------------


def plot_bpe_vocab_growth(
    merge_steps: list[int],
    vocab_sizes: list[int],
    *,
    title: str = "BPE Vocabulary Growth",
) -> Figure:
    """Plot vocabulary size vs number of merge operations."""
    fig, ax = plt.subplots(figsize=(8, 4), constrained_layout=True)
    ax.plot(merge_steps, vocab_sizes, "o-", color="#2196F3", linewidth=2)
    ax.set_xlabel("Merge Operations")
    ax.set_ylabel("Vocabulary Size")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    return fig


# ---------------------------------------------------------------------------
# 4. Decoding strategy comparison
# ---------------------------------------------------------------------------


def plot_decoding_comparison(
    strategies: list[str],
    log_probs: list[float],
    unique_tokens: list[int],
    *,
    title: str = "Decoding Strategy Comparison",
) -> Figure:
    """Bar chart comparing decoding strategies on log-prob and diversity."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4), constrained_layout=True)

    x = np.arange(len(strategies))
    colors = ["#4CAF50", "#2196F3", "#FF9800", "#9C27B0"]

    ax1.bar(x, log_probs, color=colors[: len(strategies)])
    ax1.set_xticks(x)
    ax1.set_xticklabels(strategies, rotation=20, ha="right")
    ax1.set_ylabel("Log-Probability")
    ax1.set_title("Sequence Log-Probability")
    ax1.grid(True, alpha=0.3, axis="y")

    ax2.bar(x, unique_tokens, color=colors[: len(strategies)])
    ax2.set_xticks(x)
    ax2.set_xticklabels(strategies, rotation=20, ha="right")
    ax2.set_ylabel("Unique Tokens")
    ax2.set_title("Token Diversity")
    ax2.grid(True, alpha=0.3, axis="y")

    fig.suptitle(title)
    return fig


# ---------------------------------------------------------------------------
# 5. Temperature effect
# ---------------------------------------------------------------------------


def plot_temperature_effect(
    temperatures: NDArray[np.floating],
    entropies: NDArray[np.floating],
    *,
    title: str = "Temperature vs Output Entropy",
) -> Figure:
    """Plot how sampling entropy varies with temperature."""
    fig, ax = plt.subplots(figsize=(8, 4), constrained_layout=True)
    ax.plot(temperatures, entropies, "o-", color="#FF5722", linewidth=2)
    ax.set_xlabel("Temperature")
    ax.set_ylabel("Entropy (nats)")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    return fig


# ---------------------------------------------------------------------------
# 6. MoE expert utilization
# ---------------------------------------------------------------------------


def plot_expert_utilization(
    utilization: NDArray[np.floating],
    *,
    title: str = "MoE Expert Utilization",
) -> Figure:
    """Bar chart of expert utilization fractions."""
    fig, ax = plt.subplots(figsize=(8, 4), constrained_layout=True)
    num_experts = len(utilization)
    x = np.arange(num_experts)
    uniform = 1.0 / num_experts

    ax.bar(x, utilization, color="#2196F3", alpha=0.8, label="Actual")
    ax.axhline(uniform, color="#F44336", linestyle="--", linewidth=1.5, label="Uniform")
    ax.set_xlabel("Expert Index")
    ax.set_ylabel("Fraction of Tokens")
    ax.set_title(title)
    ax.set_xticks(x)
    ax.legend()
    ax.grid(True, alpha=0.3, axis="y")
    return fig


# ---------------------------------------------------------------------------
# 7. Speculative decoding
# ---------------------------------------------------------------------------


def plot_speculative_speedup(
    alphas: NDArray[np.floating],
    draft_lengths: list[int],
    speedups: dict[int, NDArray[np.floating]],
    *,
    title: str = "Speculative Decoding Speedup",
) -> Figure:
    """Plot expected speedup vs acceptance rate for different draft lengths."""
    fig, ax = plt.subplots(figsize=(8, 5), constrained_layout=True)
    colors = ["#4CAF50", "#2196F3", "#FF9800", "#9C27B0", "#F44336"]
    for dl, color in zip(draft_lengths, colors, strict=False):
        ax.plot(alphas, speedups[dl], linewidth=2, color=color, label=f"K={dl}")
    ax.axhline(1.0, color="gray", linestyle="--", linewidth=1, alpha=0.5)
    ax.set_xlabel("Acceptance Rate (alpha)")
    ax.set_ylabel("Speedup Factor")
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)
    return fig
