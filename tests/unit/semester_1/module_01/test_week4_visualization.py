"""Tests for Week 4 visualization utilities."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.figure import Figure

from src.semester_1.module_01_transformers.week_4_apis.models import MODEL_REGISTRY
from src.semester_1.module_01_transformers.week_4_apis.retry import compare_strategies
from src.semester_1.module_01_transformers.week_4_apis.visualization import (
    plot_capability_matrix,
    plot_context_windows,
    plot_cost_breakdown,
    plot_cost_comparison,
    plot_retry_distributions,
)


def _sample_models() -> list:
    return [
        MODEL_REGISTRY["gpt-4o"],
        MODEL_REGISTRY["claude-sonnet-4-20250514"],
        MODEL_REGISTRY["gemini-1.5-pro"],
    ]


class TestPlotCostComparison:
    def test_returns_figure(self) -> None:
        fig = plot_cost_comparison(_sample_models())
        assert isinstance(fig, Figure)
        plt.close(fig)


class TestPlotContextWindows:
    def test_returns_figure(self) -> None:
        fig = plot_context_windows(_sample_models())
        assert isinstance(fig, Figure)
        plt.close(fig)


class TestPlotRetryDistributions:
    def test_returns_figure(self) -> None:
        fig = plot_retry_distributions(compare_strategies(max_attempts=4, num_simulations=200))
        assert isinstance(fig, Figure)
        plt.close(fig)


class TestPlotCostBreakdown:
    def test_returns_figure(self) -> None:
        fig = plot_cost_breakdown(_sample_models())
        assert isinstance(fig, Figure)
        plt.close(fig)


class TestPlotCapabilityMatrix:
    def test_returns_figure(self) -> None:
        fig = plot_capability_matrix(_sample_models())
        assert isinstance(fig, Figure)
        plt.close(fig)
