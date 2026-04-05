"""Visualization utilities for Week 4: LLM landscape and API analysis.

Provides publication-quality plots for model comparison, cost analysis,
retry strategy evaluation, and token estimation accuracy.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import matplotlib.pyplot as plt
import numpy as np

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure
    from numpy.typing import NDArray

    from src.semester_1.module_01_transformers.week_4_apis.models import ModelInfo
    from src.semester_1.module_01_transformers.week_4_apis.retry import RetryAnalysis


# ---------------------------------------------------------------------------
# Colour palette
# ---------------------------------------------------------------------------

COLOURS = [
    "#2563eb",  # blue
    "#dc2626",  # red
    "#16a34a",  # green
    "#9333ea",  # purple
    "#ea580c",  # orange
    "#0891b2",  # cyan
    "#ca8a04",  # yellow
    "#6366f1",  # indigo
    "#ec4899",  # pink
]


def _apply_style(ax: Axes) -> None:
    """Apply consistent styling to an axes object."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", alpha=0.3, linestyle="--")


# ---------------------------------------------------------------------------
# Model cost comparison
# ---------------------------------------------------------------------------


def plot_cost_comparison(
    models: list[ModelInfo],
    input_tokens: int = 1000,
    output_tokens: int = 500,
    *,
    ax: Axes | None = None,
) -> Figure:
    """Bar chart comparing per-request cost across models.

    Args:
        models: Models to compare.
        input_tokens: Input token count for cost calculation.
        output_tokens: Output token count for cost calculation.
        ax: Optional matplotlib axes.

    Returns:
        Matplotlib figure.
    """
    from src.semester_1.module_01_transformers.week_4_apis.models import (
        estimate_request_cost,
    )

    costs = [estimate_request_cost(m, input_tokens, output_tokens) for m in models]
    names = [m.display_name for m in models]

    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 6))
    else:
        fig = cast("Figure", ax.figure)

    colours = [COLOURS[i % len(COLOURS)] for i in range(len(models))]
    bars = ax.barh(names, costs, color=colours, edgecolor="white", linewidth=0.5)
    ax.set_xlabel("Cost per request (USD)")
    ax.set_title(f"Model Cost Comparison ({input_tokens:,} in / {output_tokens:,} out tokens)")
    _apply_style(ax)

    # Annotate bars
    for bar, cost in zip(bars, costs, strict=False):
        ax.text(
            bar.get_width() + max(costs) * 0.01,
            bar.get_y() + bar.get_height() / 2,
            f"${cost:.6f}",
            va="center",
            fontsize=8,
        )

    plt.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Context window comparison
# ---------------------------------------------------------------------------


def plot_context_windows(
    models: list[ModelInfo],
    *,
    ax: Axes | None = None,
) -> Figure:
    """Horizontal bar chart of context window sizes.

    Args:
        models: Models to compare.
        ax: Optional matplotlib axes.

    Returns:
        Matplotlib figure.
    """
    names = [m.display_name for m in models]
    windows = [m.context_window for m in models]

    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 6))
    else:
        fig = cast("Figure", ax.figure)

    colours = [COLOURS[i % len(COLOURS)] for i in range(len(models))]
    ax.barh(names, windows, color=colours, edgecolor="white", linewidth=0.5)
    ax.set_xlabel("Context window (tokens)")
    ax.set_title("Context Window Comparison")
    ax.set_xscale("log")
    _apply_style(ax)
    plt.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Retry strategy comparison
# ---------------------------------------------------------------------------


def plot_retry_distributions(
    analyses: list[RetryAnalysis],
    simulation_data: dict[str, NDArray[np.floating]] | None = None,
    *,
    ax: Axes | None = None,
) -> Figure:
    """Box or violin plot of retry total-wait distributions.

    If *simulation_data* is provided, shows violin/box plots of the raw
    simulation samples.  Otherwise, summarises the ``RetryAnalysis``
    statistics as a bar chart of expected wait times with p95 error bars.

    Args:
        analyses: Strategy analysis records.
        simulation_data: Optional mapping strategy_name → simulation array.
        ax: Optional matplotlib axes.

    Returns:
        Matplotlib figure.
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 6))
    else:
        fig = cast("Figure", ax.figure)

    if simulation_data is not None:
        data = [simulation_data[a.strategy] for a in analyses]
        labels = [a.strategy for a in analyses]
        ax.violinplot(data, showmeans=True, showmedians=True)
        ax.set_xticks(range(1, len(labels) + 1))
        ax.set_xticklabels(labels)
    else:
        names = [a.strategy for a in analyses]
        means = [a.simulated_mean for a in analyses]
        p95s = [a.simulated_p95 for a in analyses]
        errors = [p - m for p, m in zip(p95s, means, strict=False)]
        colours = [COLOURS[i % len(COLOURS)] for i in range(len(analyses))]
        ax.bar(names, means, yerr=errors, color=colours, capsize=4, edgecolor="white")

    ax.set_ylabel("Total wait time (seconds)")
    ax.set_title("Retry Strategy Wait-Time Distribution")
    _apply_style(ax)
    plt.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Cost breakdown (input vs output)
# ---------------------------------------------------------------------------


def plot_cost_breakdown(
    models: list[ModelInfo],
    input_tokens: int = 1000,
    output_tokens: int = 500,
    *,
    ax: Axes | None = None,
) -> Figure:
    """Stacked bar chart showing input vs output cost contributions.

    Args:
        models: Models to compare.
        input_tokens: Input token count.
        output_tokens: Output token count.
        ax: Optional matplotlib axes.

    Returns:
        Matplotlib figure.
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 6))
    else:
        fig = cast("Figure", ax.figure)

    names = [m.display_name for m in models]
    in_costs = [input_tokens * m.pricing.input_per_million / 1e6 for m in models]
    out_costs = [output_tokens * m.pricing.output_per_million / 1e6 for m in models]

    y_pos = np.arange(len(names))
    ax.barh(y_pos, in_costs, label="Input", color=COLOURS[0], edgecolor="white")
    ax.barh(y_pos, out_costs, left=in_costs, label="Output", color=COLOURS[1], edgecolor="white")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(names)
    ax.set_xlabel("Cost per request (USD)")
    ax.set_title("Input vs Output Cost Breakdown")
    ax.legend()
    _apply_style(ax)
    plt.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Capability matrix heatmap
# ---------------------------------------------------------------------------


def plot_capability_matrix(
    models: list[ModelInfo],
    *,
    ax: Axes | None = None,
) -> Figure:
    """Heatmap of model capability flags.

    Args:
        models: Models to compare.
        ax: Optional matplotlib axes.

    Returns:
        Matplotlib figure.
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 6))
    else:
        fig = cast("Figure", ax.figure)

    cap_names = [
        "Tools",
        "Streaming",
        "Vision",
        "Structured Output",
        "System Prompt",
    ]
    matrix = np.array(
        [
            [
                m.capabilities.supports_tools,
                m.capabilities.supports_streaming,
                m.capabilities.supports_vision,
                m.capabilities.supports_structured_output,
                m.capabilities.supports_system_prompt,
            ]
            for m in models
        ],
        dtype=np.float64,
    )

    model_names = [m.display_name for m in models]
    ax.imshow(matrix, cmap="RdYlGn", aspect="auto", vmin=0, vmax=1)
    ax.set_xticks(range(len(cap_names)))
    ax.set_xticklabels(cap_names, rotation=45, ha="right")
    ax.set_yticks(range(len(model_names)))
    ax.set_yticklabels(model_names)
    ax.set_title("Model Capability Matrix")

    # Annotate cells
    for i in range(len(model_names)):
        for j in range(len(cap_names)):
            ax.text(
                j,
                i,
                "✓" if matrix[i, j] else "✗",
                ha="center",
                va="center",
                fontsize=12,
                color="white" if matrix[i, j] else "gray",
            )

    plt.tight_layout()
    return fig
