"""Visualization utilities for Week 2: Pre-training & Alignment.

Plotting functions for training curves, learning-rate schedules,
reward distributions, DPO loss landscapes, alignment comparisons,
reward hacking, and KL-penalty trade-offs.
"""

import matplotlib
import numpy as np
from numpy.typing import NDArray

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.figure import Figure


def plot_training_curves(
    loss_values: NDArray[np.floating] | list[float],
    *,
    title: str = "Training Curves",
) -> Figure:
    """Plot loss and perplexity over training steps.

    Left y-axis: cross-entropy loss.
    Right y-axis: perplexity = exp(loss).
    """
    loss_arr = np.asarray(loss_values, dtype=np.float64)
    steps = np.arange(len(loss_arr))
    ppl = np.exp(loss_arr)

    fig, ax1 = plt.subplots(figsize=(8, 4), constrained_layout=True)
    color_loss = "#2196F3"
    color_ppl = "#FF5722"

    ax1.set_xlabel("Step")
    ax1.set_ylabel("Cross-Entropy Loss", color=color_loss)
    ax1.plot(steps, loss_arr, color=color_loss, linewidth=1.5, label="Loss")
    ax1.tick_params(axis="y", labelcolor=color_loss)

    ax2 = ax1.twinx()
    ax2.set_ylabel("Perplexity", color=color_ppl)
    ax2.plot(steps, ppl, color=color_ppl, linewidth=1.5, linestyle="--", label="PPL")
    ax2.tick_params(axis="y", labelcolor=color_ppl)

    ax1.set_title(title)
    fig.legend(loc="upper right", bbox_to_anchor=(0.95, 0.95))
    return fig


def plot_lr_schedule(
    max_lr: float,
    min_lr: float,
    warmup_steps: int,
    total_steps: int,
    *,
    title: str = "Learning-Rate Schedule (Warmup + Cosine Decay)",
) -> Figure:
    """Visualize warmup + cosine-decay learning-rate schedule."""
    from src.semester_1.module_01_transformers.week_2_pretraining.pretraining import (
        LRScheduleConfig,
        warmup_cosine_schedule,
    )

    config = LRScheduleConfig(
        max_lr=max_lr,
        min_lr=min_lr,
        warmup_steps=warmup_steps,
        total_steps=total_steps,
    )
    steps = np.arange(total_steps)
    lrs = [warmup_cosine_schedule(int(s), config) for s in steps]

    fig, ax = plt.subplots(figsize=(8, 4), constrained_layout=True)
    ax.plot(steps, lrs, color="#4CAF50", linewidth=1.5)
    ax.axvline(warmup_steps, color="gray", linestyle=":", alpha=0.7, label="End warmup")
    ax.set_xlabel("Step")
    ax.set_ylabel("Learning Rate")
    ax.set_title(title)
    ax.legend()
    return fig


def plot_reward_distribution(
    chosen_rewards: NDArray[np.floating],
    rejected_rewards: NDArray[np.floating],
    *,
    title: str = "Reward Distribution (Chosen vs Rejected)",
) -> Figure:
    """Histogram of reward scores for chosen and rejected responses."""
    fig, ax = plt.subplots(figsize=(8, 4), constrained_layout=True)
    bins = np.linspace(
        min(np.min(chosen_rewards), np.min(rejected_rewards)),
        max(np.max(chosen_rewards), np.max(rejected_rewards)),
        30,
    ).tolist()
    ax.hist(chosen_rewards, bins=bins, alpha=0.6, color="#4CAF50", label="Chosen")
    ax.hist(rejected_rewards, bins=bins, alpha=0.6, color="#F44336", label="Rejected")
    ax.set_xlabel("Reward Score")
    ax.set_ylabel("Count")
    ax.set_title(title)
    ax.legend()
    return fig


def plot_dpo_loss_landscape(
    beta: float = 0.1,
    *,
    title: str = "DPO Loss Landscape",
) -> Figure:
    r"""Contour plot of DPO loss over log-probability margins.

    x-axis: chosen log-ratio  :math:`\log\pi(y_w)/\pi_{\mathrm{ref}}(y_w)`.
    y-axis: rejected log-ratio :math:`\log\pi(y_l)/\pi_{\mathrm{ref}}(y_l)`.
    """
    margin = np.linspace(-5, 5, 200)
    chosen_lr, rejected_lr = np.meshgrid(margin, margin)
    delta = chosen_lr - rejected_lr
    loss = np.logaddexp(0.0, -beta * delta)

    fig, ax = plt.subplots(figsize=(7, 6), constrained_layout=True)
    cs = ax.contourf(chosen_lr, rejected_lr, loss, levels=30, cmap="RdYlGn_r")
    fig.colorbar(cs, ax=ax, label="DPO Loss")
    ax.plot(margin, margin, "k--", linewidth=0.8, alpha=0.5, label="δ = 0")
    ax.set_xlabel("Chosen log-ratio  log π(y_w) / π_ref(y_w)")
    ax.set_ylabel("Rejected log-ratio  log π(y_l) / π_ref(y_l)")
    ax.set_title(f"{title}  (β = {beta})")
    ax.legend()
    return fig


def plot_alignment_comparison(
    comparison: dict[str, dict[str, float]],
    *,
    title: str = "Alignment Method Comparison",
) -> Figure:
    """Grouped bar chart comparing principle scores across methods."""
    methods = list(comparison.keys())
    principles = list(next(iter(comparison.values())).keys())
    n_methods = len(methods)
    n_principles = len(principles)

    x = np.arange(n_principles)
    width = 0.8 / n_methods
    colors = ["#9E9E9E", "#2196F3", "#4CAF50", "#FF9800", "#9C27B0"]

    fig, ax = plt.subplots(figsize=(8, 5), constrained_layout=True)
    for i, method in enumerate(methods):
        vals = [comparison[method][p] for p in principles]
        ax.bar(x + i * width, vals, width, label=method, color=colors[i % len(colors)])

    ax.set_xticks(x + width * (n_methods - 1) / 2)
    ax.set_xticklabels(principles)
    ax.set_ylabel("Mean Score")
    ax.set_title(title)
    ax.legend()
    ax.axhline(0, color="black", linewidth=0.5)
    return fig


def plot_reward_hacking(
    hacking_data: dict[str, NDArray[np.floating]],
    *,
    title: str = "Reward Hacking",
) -> Figure:
    """Show proxy reward increasing while true quality declines."""
    pressure = hacking_data["optimization_pressure"]
    proxy = hacking_data["reward_model_score"]
    true = hacking_data["true_quality"]

    fig, ax = plt.subplots(figsize=(8, 4), constrained_layout=True)
    ax.plot(pressure, proxy, color="#2196F3", linewidth=1.5, label="Proxy Reward")
    ax.plot(pressure, true, color="#F44336", linewidth=1.5, label="True Quality")
    ax.axhline(0, color="gray", linewidth=0.5, linestyle=":")
    ax.set_xlabel("Optimization Pressure")
    ax.set_ylabel("Score")
    ax.set_title(title)
    ax.legend()
    return fig


def plot_kl_penalty_tradeoff(
    kl_data: dict[str, NDArray[np.floating]],
    *,
    title: str = "KL Penalty Trade-off",
) -> Figure:
    """Show how β modulates the reward-KL balance."""
    betas = kl_data["beta_values"]
    rewards = kl_data["mean_rlhf_reward"]
    kls = kl_data["mean_kl"]

    fig, ax1 = plt.subplots(figsize=(8, 4), constrained_layout=True)
    color_r = "#4CAF50"
    color_k = "#FF5722"

    ax1.set_xlabel("β (KL penalty coefficient)")
    ax1.set_ylabel("Mean RLHF Reward", color=color_r)
    ax1.plot(betas, rewards, "o-", color=color_r, linewidth=1.5, label="Reward")
    ax1.tick_params(axis="y", labelcolor=color_r)

    ax2 = ax1.twinx()
    ax2.set_ylabel("Mean KL divergence", color=color_k)
    ax2.plot(betas, kls, "s--", color=color_k, linewidth=1.5, label="KL")
    ax2.tick_params(axis="y", labelcolor=color_k)

    ax1.set_title(title)
    fig.legend(loc="upper center", bbox_to_anchor=(0.5, 0.92), ncol=2)
    return fig
