"""Tests for Week 3 visualization utilities."""

import matplotlib

matplotlib.use("Agg")

import numpy as np
from matplotlib.figure import Figure

from src.semester_1.module_01_transformers.week_3_inference.visualization import (
    plot_bpe_vocab_growth,
    plot_decoding_comparison,
    plot_emergent_abilities,
    plot_expert_utilization,
    plot_scaling_laws,
    plot_speculative_speedup,
    plot_temperature_effect,
)


class TestPlotScalingLaws:
    def test_returns_figure(self) -> None:
        x = np.logspace(8, 12, 10)
        fig = plot_scaling_laws(x, 1.0 / x**0.05, 1.0 / x**0.03)
        assert isinstance(fig, Figure)


class TestPlotEmergentAbilities:
    def test_returns_figure(self) -> None:
        lc = np.linspace(18, 28, 50)
        abilities = {"Math": 1.0 / (1.0 + np.exp(-(lc - 22)))}
        fig = plot_emergent_abilities(lc, abilities)
        assert isinstance(fig, Figure)


class TestPlotBPEVocabGrowth:
    def test_returns_figure(self) -> None:
        fig = plot_bpe_vocab_growth([0, 5, 10, 15], [26, 30, 34, 38])
        assert isinstance(fig, Figure)


class TestPlotDecodingComparison:
    def test_returns_figure(self) -> None:
        fig = plot_decoding_comparison(
            ["greedy", "temp", "top-k", "top-p"],
            [-10.0, -12.0, -11.5, -11.0],
            [5, 8, 7, 6],
        )
        assert isinstance(fig, Figure)


class TestPlotTemperatureEffect:
    def test_returns_figure(self) -> None:
        temps = np.linspace(0.1, 3.0, 20)
        ents = np.log(temps + 1)
        fig = plot_temperature_effect(temps, ents)
        assert isinstance(fig, Figure)


class TestPlotExpertUtilization:
    def test_returns_figure(self) -> None:
        util = np.array([0.3, 0.25, 0.25, 0.2])
        fig = plot_expert_utilization(util)
        assert isinstance(fig, Figure)


class TestPlotSpeculativeSpeedup:
    def test_returns_figure(self) -> None:
        alphas = np.linspace(0, 1, 50)
        speedups = {3: alphas * 2, 5: alphas * 3}
        fig = plot_speculative_speedup(alphas, [3, 5], speedups)
        assert isinstance(fig, Figure)
