"""Tests for Week 2 visualization module."""

from __future__ import annotations

import matplotlib
import numpy as np

matplotlib.use("Agg")

from matplotlib.figure import Figure

from src.semester_1.module_01_transformers.week_2_pretraining.visualization import (
    plot_alignment_comparison,
    plot_dpo_loss_landscape,
    plot_kl_penalty_tradeoff,
    plot_lr_schedule,
    plot_reward_distribution,
    plot_reward_hacking,
    plot_training_curves,
)


class TestWeek2Visualization:
    """Smoke tests — each function returns a Figure without errors."""

    def test_plot_training_curves(self) -> None:
        fig = plot_training_curves([2.0, 1.5, 1.2, 1.0, 0.9])
        assert isinstance(fig, Figure)

    def test_plot_lr_schedule(self) -> None:
        fig = plot_lr_schedule(max_lr=1e-3, min_lr=1e-5, warmup_steps=100, total_steps=1000)
        assert isinstance(fig, Figure)

    def test_plot_reward_distribution(self) -> None:
        rng = np.random.default_rng(0)
        fig = plot_reward_distribution(rng.normal(1, 0.5, 100), rng.normal(-1, 0.5, 100))
        assert isinstance(fig, Figure)

    def test_plot_dpo_loss_landscape(self) -> None:
        fig = plot_dpo_loss_landscape(beta=0.1)
        assert isinstance(fig, Figure)

    def test_plot_alignment_comparison(self) -> None:
        data = {
            "unaligned": {"helpfulness": 0.0, "harmlessness": 0.0},
            "aligned": {"helpfulness": 1.0, "harmlessness": 0.8},
        }
        fig = plot_alignment_comparison(data)
        assert isinstance(fig, Figure)

    def test_plot_reward_hacking(self) -> None:
        x = np.linspace(0, 5, 20)
        data = {
            "optimization_pressure": x,
            "reward_model_score": x,
            "true_quality": x - 0.1 * x**2,
        }
        fig = plot_reward_hacking(data)
        assert isinstance(fig, Figure)

    def test_plot_kl_penalty_tradeoff(self) -> None:
        data = {
            "beta_values": np.array([0.0, 0.1, 0.5, 1.0]),
            "mean_rlhf_reward": np.array([1.0, 0.8, 0.5, 0.2]),
            "mean_kl": np.array([5.0, 5.0, 5.0, 5.0]),
        }
        fig = plot_kl_penalty_tradeoff(data)
        assert isinstance(fig, Figure)
