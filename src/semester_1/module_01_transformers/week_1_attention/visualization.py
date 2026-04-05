"""Attention pattern visualization utilities.

Provides functions to visualize attention weights, positional encodings,
and their properties. Designed for use in lectures and lab sessions to
build intuition about how attention mechanisms operate.

All functions return matplotlib Figure objects for maximum flexibility
(display in notebooks, save to file, or embed in presentations).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from matplotlib.figure import Figure
    from numpy.typing import NDArray


def plot_attention_weights(
    weights: NDArray[np.floating],
    query_labels: list[str] | None = None,
    key_labels: list[str] | None = None,
    title: str = "Attention Weights",
) -> Figure:
    """Visualize a single attention weight matrix as a heatmap.

    Each row shows the attention distribution for one query position over all
    key positions. Brighter colors indicate higher attention weights.

    Args:
        weights: Attention weight matrix. Shape: (seq_len_q, seq_len_k).
        query_labels: Optional labels for query positions (y-axis).
        key_labels: Optional labels for key positions (x-axis).
        title: Plot title.

    Returns:
        Matplotlib Figure.
    """
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(weights, cmap="viridis", aspect="auto", vmin=0, vmax=1)
    fig.colorbar(im, ax=ax, label="Attention Weight")

    if query_labels is not None:
        ax.set_yticks(range(len(query_labels)))
        ax.set_yticklabels(query_labels)
    if key_labels is not None:
        ax.set_xticks(range(len(key_labels)))
        ax.set_xticklabels(key_labels, rotation=45, ha="right")

    ax.set_xlabel("Key Position")
    ax.set_ylabel("Query Position")
    ax.set_title(title)
    fig.tight_layout()

    return fig


def plot_multi_head_attention(
    head_weights: NDArray[np.floating],
    token_labels: list[str] | None = None,
    max_heads: int = 8,
) -> Figure:
    """Visualize attention patterns across multiple heads.

    Shows each head's attention matrix side-by-side, revealing how different
    heads learn different attention patterns (e.g., local attention, global
    attention, syntactic relationships).

    Args:
        head_weights: Per-head attention weights.
            Shape: (num_heads, seq_len_q, seq_len_k).
        token_labels: Optional token labels for axes.
        max_heads: Maximum number of heads to display.

    Returns:
        Matplotlib Figure with one subplot per head.
    """
    import matplotlib.pyplot as plt

    num_heads = min(head_weights.shape[0], max_heads)
    cols = min(num_heads, 4)
    rows = (num_heads + cols - 1) // cols

    fig, axes = plt.subplots(
        rows,
        cols,
        figsize=(4 * cols, 3.5 * rows),
        squeeze=False,
        constrained_layout=True,
    )

    for i in range(num_heads):
        row, col = divmod(i, cols)
        ax = axes[row][col]
        im = ax.imshow(head_weights[i], cmap="viridis", aspect="auto", vmin=0, vmax=1)
        ax.set_title(f"Head {i}")
        ax.set_xlabel("Key")
        ax.set_ylabel("Query")

        if token_labels is not None:
            ax.set_xticks(range(len(token_labels)))
            ax.set_xticklabels(token_labels, rotation=45, ha="right", fontsize=7)
            ax.set_yticks(range(len(token_labels)))
            ax.set_yticklabels(token_labels, fontsize=7)

    # Hide unused subplots
    for i in range(num_heads, rows * cols):
        row, col = divmod(i, cols)
        axes[row][col].set_visible(False)

    fig.colorbar(im, ax=axes.ravel().tolist(), label="Attention Weight", shrink=0.6)
    fig.suptitle("Multi-Head Attention Patterns", fontsize=14)

    return fig


def plot_positional_encoding(
    encoding: NDArray[np.floating],
    max_positions: int = 128,
    max_dims: int = 64,
) -> Figure:
    """Visualize positional encoding as a heatmap.

    The visualization reveals the sinusoidal structure: low-index dimensions
    oscillate rapidly (high frequency), while high-index dimensions change
    slowly (low frequency). This multi-scale representation allows the model
    to capture both local and global positional information.

    Args:
        encoding: Positional encoding matrix. Shape: (seq_len, d_model).
        max_positions: Maximum positions to display.
        max_dims: Maximum dimensions to display.

    Returns:
        Matplotlib Figure.
    """
    import matplotlib.pyplot as plt

    display = encoding[:max_positions, :max_dims]

    fig, ax = plt.subplots(figsize=(12, 6))
    im = ax.imshow(display.T, cmap="RdBu", aspect="auto", interpolation="nearest")
    fig.colorbar(im, ax=ax, label="Encoding Value")

    ax.set_xlabel("Position")
    ax.set_ylabel("Dimension")
    ax.set_title("Sinusoidal Positional Encoding")
    fig.tight_layout()

    return fig


def plot_positional_similarity(
    encoding: NDArray[np.floating],
    max_positions: int = 64,
) -> Figure:
    """Visualize the pairwise similarity of positional encodings.

    Computes the dot product between positional encoding vectors at all
    pairs of positions. The resulting matrix should show:
    1. Maximum values on the diagonal (self-similarity)
    2. Smooth decay as distance increases
    3. Translation invariance: diagonals have roughly constant values

    This confirms that the encoding captures relative position information.

    Args:
        encoding: Positional encoding matrix. Shape: (seq_len, d_model).
        max_positions: Maximum positions to include.

    Returns:
        Matplotlib Figure.
    """
    import matplotlib.pyplot as plt

    enc = encoding[:max_positions]
    similarity = np.matmul(enc, enc.T)
    display_positions = enc.shape[0]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Full similarity matrix
    im0 = axes[0].imshow(similarity, cmap="viridis", aspect="auto")
    fig.colorbar(im0, ax=axes[0], label="Dot Product")
    axes[0].set_title("Positional Encoding Similarity")
    axes[0].set_xlabel("Position")
    axes[0].set_ylabel("Position")

    # Similarity as a function of distance (first row as representative)
    distances = np.arange(display_positions)
    axes[1].plot(distances, similarity[0], linewidth=1.5)
    axes[1].set_xlabel("Distance from Position 0")
    axes[1].set_ylabel("Dot Product")
    axes[1].set_title("Similarity vs Distance")
    axes[1].grid(True, alpha=0.3)

    fig.tight_layout()
    return fig


def plot_scaling_effect(
    d_k_values: list[int] | None = None,
    seq_len: int = 32,
    num_samples: int = 1000,
) -> Figure:
    """Visualize why scaling by 1/sqrt(d_k) matters for attention.

    Demonstrates that without scaling, as d_k grows:
    1. The variance of dot products grows proportionally to d_k
    2. Softmax outputs become increasingly peaked (low entropy)
    3. Gradients vanish in the saturated softmax regions

    With scaling, variance stays near 1 regardless of d_k.

    Args:
        d_k_values: List of d_k dimensions to compare.
        seq_len: Sequence length for the demonstration.
        num_samples: Number of random samples for statistics.

    Returns:
        Matplotlib Figure with variance and entropy comparisons.
    """
    import matplotlib.pyplot as plt

    from src.semester_1.module_01_transformers.week_1_attention.attention import softmax

    if d_k_values is None:
        d_k_values = [4, 16, 64, 256, 1024]

    rng = np.random.default_rng(42)

    unscaled_vars = []
    scaled_vars = []
    unscaled_entropies = []
    scaled_entropies = []

    for d_k in d_k_values:
        q = rng.standard_normal((num_samples, seq_len, d_k))
        k = rng.standard_normal((num_samples, seq_len, d_k))

        # Unscaled dot product
        scores_unscaled = np.matmul(q, k.swapaxes(-2, -1))
        # Scaled dot product
        scores_scaled = scores_unscaled / np.sqrt(d_k)

        # Variance of raw scores
        unscaled_vars.append(float(np.var(scores_unscaled)))
        scaled_vars.append(float(np.var(scores_scaled)))

        # Entropy of attention distributions
        weights_unscaled = softmax(scores_unscaled)
        weights_scaled = softmax(scores_scaled)

        entropy_unscaled = -np.sum(weights_unscaled * np.log(weights_unscaled + 1e-10), axis=-1)
        entropy_scaled = -np.sum(weights_scaled * np.log(weights_scaled + 1e-10), axis=-1)

        unscaled_entropies.append(float(np.mean(entropy_unscaled)))
        scaled_entropies.append(float(np.mean(entropy_scaled)))

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # Variance comparison
    x = np.arange(len(d_k_values))
    width = 0.35
    axes[0].bar(x - width / 2, unscaled_vars, width, label="Unscaled", color="#e74c3c")
    axes[0].bar(x + width / 2, scaled_vars, width, label="Scaled (/ sqrt(d_k))", color="#2ecc71")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([str(v) for v in d_k_values])
    axes[0].set_xlabel("d_k (Key Dimension)")
    axes[0].set_ylabel("Score Variance")
    axes[0].set_title("Dot Product Variance vs d_k")
    axes[0].legend()
    axes[0].set_yscale("log")
    axes[0].grid(True, alpha=0.3)

    # Entropy comparison
    max_entropy = np.log(seq_len)
    axes[1].plot(d_k_values, unscaled_entropies, "o-", label="Unscaled", color="#e74c3c")
    axes[1].plot(d_k_values, scaled_entropies, "s-", label="Scaled", color="#2ecc71")
    axes[1].axhline(
        y=max_entropy, color="gray", linestyle="--", label=f"Max entropy (ln {seq_len})"
    )
    axes[1].set_xlabel("d_k (Key Dimension)")
    axes[1].set_ylabel("Attention Entropy (nats)")
    axes[1].set_title("Softmax Entropy vs d_k")
    axes[1].legend()
    axes[1].set_xscale("log")
    axes[1].grid(True, alpha=0.3)

    fig.suptitle(
        "Why Scaling Matters: Without 1/sqrt(d_k), attention collapses to near-one-hot",
        fontsize=12,
    )
    fig.tight_layout()

    return fig
