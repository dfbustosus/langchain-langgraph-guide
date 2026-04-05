"""Tests for visualization utilities.

These are smoke tests that verify the plotting layer returns matplotlib
Figure objects and can be saved without error using a non-interactive backend.
"""

from pathlib import Path

import matplotlib
import numpy as np

from src.semester_1.module_01_transformers.week_1_attention.visualization import (
    plot_attention_weights,
    plot_multi_head_attention,
    plot_positional_encoding,
    plot_positional_similarity,
    plot_scaling_effect,
)

matplotlib.use("Agg")


class TestVisualization:
    """Smoke tests for plotting functions."""

    def test_plot_attention_weights_returns_figure(self, tmp_path: Path) -> None:
        weights = np.array(
            [
                [0.7, 0.2, 0.1],
                [0.1, 0.8, 0.1],
                [0.2, 0.2, 0.6],
            ],
            dtype=np.float64,
        )
        figure = plot_attention_weights(weights)
        output = tmp_path / "attention.png"
        figure.savefig(output)
        assert output.exists()

    def test_plot_multi_head_attention_returns_figure(self, tmp_path: Path) -> None:
        rng = np.random.default_rng(42)
        head_weights = rng.random((4, 6, 6))
        head_weights = head_weights / np.sum(head_weights, axis=-1, keepdims=True)
        figure = plot_multi_head_attention(head_weights)
        output = tmp_path / "multi_head.png"
        figure.savefig(output)
        assert output.exists()

    def test_plot_positional_encoding_returns_figure(self, tmp_path: Path) -> None:
        rng = np.random.default_rng(42)
        encoding = rng.standard_normal((32, 16))
        figure = plot_positional_encoding(encoding)
        output = tmp_path / "positional_encoding.png"
        figure.savefig(output)
        assert output.exists()

    def test_plot_positional_similarity_returns_figure(self, tmp_path: Path) -> None:
        rng = np.random.default_rng(42)
        encoding = rng.standard_normal((32, 16))
        figure = plot_positional_similarity(encoding)
        output = tmp_path / "positional_similarity.png"
        figure.savefig(output)
        assert output.exists()

    def test_plot_scaling_effect_returns_figure(self, tmp_path: Path) -> None:
        figure = plot_scaling_effect(d_k_values=[4, 8, 16], seq_len=8, num_samples=32)
        output = tmp_path / "scaling_effect.png"
        figure.savefig(output)
        assert output.exists()
