"""Week 2 demonstration: Pre-training, Alignment & the LLM Training Pipeline.

Run from the repository root::

    python -m src.semester_1.module_01_transformers.week_2_pretraining.demo
    python -m src.semester_1.module_01_transformers.week_2_pretraining.demo \
        --save-dir outputs/week_2_visualizations
"""

import argparse
import os
from pathlib import Path

import matplotlib
import numpy as np
from matplotlib.figure import Figure

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.semester_1.module_01_transformers.week_2_pretraining.constitutional import (
    compare_alignment_methods,
    constitutional_ai_loop,
    generate_rlaif_preferences,
    init_principles,
    score_response,
)
from src.semester_1.module_01_transformers.week_2_pretraining.dpo import (
    compare_dpo_rlhf_equivalence,
    dpo_loss,
    simulate_dpo_training,
)

# ── Imports ───────────────────────────────────────────────────────────────
from src.semester_1.module_01_transformers.week_2_pretraining.pretraining import (
    LRScheduleConfig,
    chinchilla_optimal,
    compare_known_models,
    cross_entropy_loss,
    log_probs_from_logits,
    perplexity,
    warmup_cosine_schedule,
)
from src.semester_1.module_01_transformers.week_2_pretraining.reward_model import (
    bradley_terry_probability,
    compute_reward,
    demonstrate_reward_hacking,
    train_reward_model,
)
from src.semester_1.module_01_transformers.week_2_pretraining.rlhf import (
    demonstrate_kl_penalty_effect,
    kl_divergence_categorical,
    ppo_clipped_objective,
    simulate_rlhf_step,
)
from src.semester_1.module_01_transformers.week_2_pretraining.sft import (
    InstructionExample,
    prepare_sft_batch,
    sft_loss,
    sft_token_accuracy,
    simulate_sft_training,
)
from src.semester_1.module_01_transformers.week_2_pretraining.visualization import (
    plot_alignment_comparison,
    plot_dpo_loss_landscape,
    plot_kl_penalty_tradeoff,
    plot_lr_schedule,
    plot_reward_distribution,
    plot_reward_hacking,
    plot_training_curves,
)

# ── CLI ───────────────────────────────────────────────────────────────────


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Week 2 Demo")
    parser.add_argument(
        "--save-dir",
        type=str,
        default=None,
        help="Directory to save visualization PNGs.",
    )
    return parser.parse_args()


def save_figure_if_requested(fig: Figure, name: str, save_dir: str | None) -> None:
    if save_dir is not None:
        Path(save_dir).mkdir(parents=True, exist_ok=True)
        path = os.path.join(save_dir, f"{name}.png")
        fig.savefig(path, dpi=150, bbox_inches="tight")
        print(f"    Saved: {path}")
    plt.close(fig)


# ── Demo sections ─────────────────────────────────────────────────────────


def section_header(num: int, title: str) -> None:
    print(f"\n{'=' * 72}")
    print(f"  {num}. {title}")
    print(f"{'=' * 72}\n")


def demo_cross_entropy(rng: np.random.Generator) -> None:
    section_header(1, "CROSS-ENTROPY LOSS & PERPLEXITY")

    vocab_size = 50
    seq_len = 10

    # Case 1: Perfect prediction
    logits_perfect = np.full((seq_len, vocab_size), -100.0)
    targets = rng.integers(0, vocab_size, size=(seq_len,))
    for i, t in enumerate(targets):
        logits_perfect[i, t] = 100.0
    loss_p = cross_entropy_loss(logits_perfect, targets)
    ppl_p = perplexity(loss_p)
    print(f"  Perfect prediction: loss = {loss_p:.8f}, PPL = {ppl_p:.4f}")

    # Case 2: Uniform prediction
    logits_uniform = np.zeros((seq_len, vocab_size))
    loss_u = cross_entropy_loss(logits_uniform, targets)
    ppl_u = perplexity(loss_u)
    print(f"  Uniform prediction: loss = {loss_u:.4f}, PPL = {ppl_u:.2f}")
    print(
        f"  Expected (log {vocab_size}): loss = {np.log(vocab_size):.4f}, PPL = {vocab_size:.2f}"
    )

    # Case 3: Random logits
    logits_rand = rng.normal(0, 1, (seq_len, vocab_size))
    loss_r = cross_entropy_loss(logits_rand, targets)
    ppl_r = perplexity(loss_r)
    print(f"  Random logits:      loss = {loss_r:.4f}, PPL = {ppl_r:.2f}")

    # Log-probs
    lp = log_probs_from_logits(logits_rand, targets)
    print(f"  Log-probs shape: {lp.shape}, mean: {np.mean(lp):.4f}")


def demo_lr_schedule() -> None:
    section_header(2, "LEARNING-RATE SCHEDULE (WARMUP + COSINE DECAY)")

    config = LRScheduleConfig(max_lr=3e-4, min_lr=1e-5, warmup_steps=2000, total_steps=100_000)
    checkpoints = [0, 1000, 2000, 10000, 50000, 99999]
    for s in checkpoints:
        lr = warmup_cosine_schedule(s, config)
        print(f"  Step {s:>6d}: lr = {lr:.2e}")


def demo_compute_estimation() -> None:
    section_header(3, "COMPUTE ESTIMATION & CHINCHILLA SCALING")

    # Chinchilla-optimal for 1e22 FLOPs
    est = chinchilla_optimal(1e22)
    print("  Budget: 1e22 FLOPs")
    print(f"  Chinchilla-optimal N: {est.optimal_params:.2e} params")
    print(f"  Chinchilla-optimal D: {est.optimal_tokens:.2e} tokens")
    print(f"  Tokens-per-param ratio: {est.tokens_per_param:.0f}")

    print()
    # Known model comparison
    models = compare_known_models()
    print(
        f"  {'Model':<16s} {'Params':>8s} {'Tokens':>8s} "
        f"{'FLOPs':>12s} {'GPU-hrs':>10s} {'Over-trained?':>14s}"
    )
    print(f"  {'-' * 70}")
    for m in models:
        print(
            f"  {m.model_name:<16s} {m.params_billions:>6.0f}B "
            f"{m.tokens_trillions:>6.1f}T "
            f"{m.estimated_flops:>12.2e} "
            f"{m.estimated_gpu_hours_a100:>10,.0f} "
            f"{'YES' if m.is_over_trained else 'no':>14s}"
        )


def demo_sft(rng: np.random.Generator) -> None:
    section_header(4, "SUPERVISED FINE-TUNING (SFT)")

    examples = [
        InstructionExample(
            prompt_tokens=np.array([0, 3, 9], dtype=np.int64),
            response_tokens=np.array([14, 15], dtype=np.int64),
        ),
        InstructionExample(
            prompt_tokens=np.array([0, 5], dtype=np.int64),
            response_tokens=np.array([22], dtype=np.int64),
        ),
    ]
    batch = prepare_sft_batch(examples, eos_token_id=1)
    print(f"  Batch input shape:   {batch.input_ids.shape}")
    print(f"  Batch target shape:  {batch.target_ids.shape}")
    print(f"  Supervised tokens:   {int(np.sum(batch.response_mask))}")

    logits = rng.normal(0.0, 0.5, size=(*batch.input_ids.shape, 32))
    random_loss = sft_loss(logits, batch.target_ids, batch.response_mask, batch.attention_mask)
    random_acc = sft_token_accuracy(
        logits,
        batch.target_ids,
        batch.response_mask,
        batch.attention_mask,
    )
    print(f"  Random model SFT loss:      {random_loss:.4f}")
    print(f"  Random model token accuracy:{random_acc:>8.2%}")

    history = simulate_sft_training(n_examples=256, num_steps=50, rng=rng)
    print("\n  Synthetic instruction-following training:")
    print(f"    Initial loss:     {history['loss'][0]:.4f}")
    print(f"    Final loss:       {history['loss'][-1]:.4f}")
    print(f"    Initial accuracy: {history['accuracy'][0]:.2%}")
    print(f"    Final accuracy:   {history['accuracy'][-1]:.2%}")


def demo_reward_model(rng: np.random.Generator) -> None:
    section_header(5, "REWARD MODEL & BRADLEY-TERRY")

    # Bradley-Terry basics
    print("  Bradley-Terry P(chosen > rejected):")
    for diff in [-2.0, -1.0, 0.0, 1.0, 2.0]:
        p = bradley_terry_probability(diff, 0.0)
        print(f"    r_w - r_l = {diff:+.1f} → P = {p:.4f}")

    # Train a reward model
    d = 16
    n = 50
    quality = rng.normal(0, 1, (d,))
    quality /= np.linalg.norm(quality)
    chosen = rng.normal(0, 1, (n, d)) + 1.0 * quality
    rejected = rng.normal(0, 1, (n, d)) - 1.0 * quality

    params, losses = train_reward_model(
        chosen, rejected, d, learning_rate=0.05, num_epochs=80, rng=rng
    )
    print("\n  Reward model training:")
    print(f"    Initial loss: {losses[0]:.4f}")
    print(f"    Final loss:   {losses[-1]:.4f}")
    r_c = compute_reward(chosen[:, np.newaxis, :], params)
    r_r = compute_reward(rejected[:, np.newaxis, :], params)
    acc = float(np.mean(r_c > r_r))
    print(f"    Accuracy on training data: {acc:.2%}")


def demo_reward_hacking() -> None:
    section_header(6, "REWARD HACKING")

    data = demonstrate_reward_hacking()
    p = data["optimization_pressure"]
    proxy = data["reward_model_score"]
    true_q = data["true_quality"]
    peak_true = int(np.argmax(true_q))

    print(f"  Proxy reward at start:    {proxy[0]:.4f}")
    print(f"  Proxy reward at end:      {proxy[-1]:.4f}")
    print(f"  True quality at start:    {true_q[0]:.4f}")
    print(f"  True quality at end:      {true_q[-1]:.4f}")
    print(f"  True quality peaks at pressure = {p[peak_true]:.2f}")
    print("  → Over-optimization degrades true quality")


def demo_rlhf(rng: np.random.Generator) -> None:
    section_header(7, "RLHF: KL DIVERGENCE & PPO")

    # KL divergence (categorical)
    p_logits = np.array([2.0, 1.0, 0.0])
    q_logits = np.array([0.0, 0.0, 0.0])
    kl = kl_divergence_categorical(p_logits, q_logits)
    print(f"  KL(peaked || uniform) = {kl:.4f}")

    kl_reverse = kl_divergence_categorical(q_logits, p_logits)
    print(f"  KL(uniform || peaked) = {kl_reverse:.4f}")
    print("  → KL is not symmetric")

    # PPO clipped objective
    adv = rng.normal(0, 1, (64,))
    lr = rng.normal(0, 0.1, (64,))
    ppo_obj = ppo_clipped_objective(adv, lr, epsilon=0.2)
    print(f"\n  PPO clipped objective (ε=0.2): {ppo_obj:.6f}")

    # Full RLHF step
    bs, sl = 16, 20
    pol_lp = rng.normal(-3, 0.5, (bs, sl))
    ref_lp = rng.normal(-3, 0.5, (bs, sl))
    rewards = rng.normal(0.5, 0.3, (bs,))

    result = simulate_rlhf_step(pol_lp, ref_lp, rewards, pol_lp)
    print("\n  RLHF step simulation:")
    print(f"    Mean raw reward:  {result.mean_reward:.4f}")
    print(f"    Mean KL:          {result.mean_kl:.4f}")
    print(f"    Mean RLHF reward: {result.mean_rlhf_reward:.4f}")
    print(f"    PPO objective:    {result.ppo_objective:.6f}")


def demo_kl_penalty() -> None:
    section_header(8, "KL PENALTY TRADE-OFF (β SWEEP)")

    data = demonstrate_kl_penalty_effect()
    betas = data["beta_values"]
    rewards = data["mean_rlhf_reward"]
    kls = data["mean_kl"]

    print(f"  {'β':>6s} {'RLHF Reward':>14s} {'Mean KL':>10s}")
    print(f"  {'-' * 32}")
    for b, r, k in zip(betas, rewards, kls, strict=True):
        print(f"  {b:>6.2f} {r:>14.4f} {k:>10.4f}")


def demo_dpo(rng: np.random.Generator) -> None:
    section_header(9, "DIRECT PREFERENCE OPTIMIZATION (DPO)")

    # DPO loss basics
    print("  DPO loss at various margins (β=0.1):")
    ref = np.zeros(1)
    for margin in [-5.0, -2.0, 0.0, 2.0, 5.0]:
        chosen = np.array([margin / 2])
        rejected = np.array([-margin / 2])
        loss = dpo_loss(chosen, rejected, ref, ref, beta=0.1)
        print(f"    δ = {margin:+.1f} → loss = {loss:.6f}")

    # Simulate DPO training
    print("\n  DPO training simulation (200 pairs, 50 steps):")
    history = simulate_dpo_training(n_pairs=200, num_steps=50, rng=rng)
    print(f"    Initial loss:     {history['loss'][0]:.4f}")
    print(f"    Final loss:       {history['loss'][-1]:.4f}")
    print(f"    Initial accuracy: {history['accuracy'][0]:.2%}")
    print(f"    Final accuracy:   {history['accuracy'][-1]:.2%}")

    # DPO-RLHF equivalence
    equiv = compare_dpo_rlhf_equivalence(n_samples=5000, rng=rng)
    print("\n  DPO-RLHF equivalence test:")
    print(f"    Ranking agreement: {equiv['ranking_agreement']:.4f}")
    print("    (1.0 = perfect agreement under optimal policy)")


def demo_constitutional(rng: np.random.Generator) -> None:
    section_header(10, "CONSTITUTIONAL AI")

    d = 32
    principles = init_principles(d, rng=rng)

    # Create a poorly-aligned response
    bad_response = rng.normal(0, 0.5, (d,)) - 0.5 * sum(p.scoring_direction for p in principles)

    print("  Initial response scores:")
    for p in principles:
        s = score_response(bad_response, p)
        print(f"    {p.name:>15s}: {s:+.4f}")

    # Run critique-revision loop
    final, history = constitutional_ai_loop(
        bad_response, principles, num_rounds=5, threshold=0.5, revision_strength=0.4
    )

    print(f"\n  After {len(history)} rounds of critique-revision:")
    for p in principles:
        s = score_response(final, p)
        print(f"    {p.name:>15s}: {s:+.4f}")

    # Rounds that triggered revision
    revised_rounds = sum(1 for h in history if h.revised)
    print(f"\n  Rounds with revision: {revised_rounds}/{len(history)}")


def demo_rlaif(rng: np.random.Generator) -> None:
    section_header(11, "RLAIF: AI-GENERATED PREFERENCES")

    d = 32
    principles = init_principles(d, rng=rng)
    p = principles[0]  # helpfulness

    # Generate response pairs
    n_pairs = 20
    pairs = [(rng.normal(0, 1, (d,)), rng.normal(0, 1, (d,))) for _ in range(n_pairs)]

    prefs = generate_rlaif_preferences(pairs, p)
    margins = [pref.margin for pref in prefs]
    print(f"  Generated {len(prefs)} preferences using '{p.name}' principle")
    print(f"  Mean margin:   {np.mean(margins):.4f}")
    print(f"  Median margin: {np.median(margins):.4f}")
    print(f"  Max margin:    {np.max(margins):.4f}")


def demo_alignment_comparison() -> None:
    section_header(12, "ALIGNMENT METHOD COMPARISON")

    results = compare_alignment_methods(d_model=32, n_responses=100)

    methods = list(results.keys())
    principles = list(next(iter(results.values())).keys())

    print(f"  {'Method':<25s}", end="")
    for p in principles:
        print(f"  {p:>14s}", end="")
    print()
    print(f"  {'-' * 70}")
    for m in methods:
        print(f"  {m:<25s}", end="")
        for p in principles:
            print(f"  {results[m][p]:>14.4f}", end="")
        print()


def demo_visualizations(save_dir: str | None, rng: np.random.Generator) -> None:
    section_header(13, "VISUALIZATION ARTIFACTS")

    artifacts: list[tuple[str, Figure]] = []

    # 1. Training curves (synthetic decreasing loss)
    steps = 200
    loss_curve = 4.0 * np.exp(-np.linspace(0, 3, steps)) + rng.normal(0, 0.05, steps)
    loss_curve = np.maximum(loss_curve, 0.5)
    fig = plot_training_curves(loss_curve)
    artifacts.append(("training_curves", fig))

    # 2. LR schedule
    fig = plot_lr_schedule(max_lr=3e-4, min_lr=1e-5, warmup_steps=2000, total_steps=100_000)
    artifacts.append(("lr_schedule", fig))

    # 3. Reward distribution
    chosen_r = rng.normal(1.0, 0.5, 200)
    rejected_r = rng.normal(-0.5, 0.8, 200)
    fig = plot_reward_distribution(chosen_r, rejected_r)
    artifacts.append(("reward_distribution", fig))

    # 4. DPO loss landscape
    fig = plot_dpo_loss_landscape(beta=0.1)
    artifacts.append(("dpo_loss_landscape", fig))

    # 5. Alignment comparison
    align_results = compare_alignment_methods(d_model=32, n_responses=100)
    fig = plot_alignment_comparison(align_results)
    artifacts.append(("alignment_comparison", fig))

    # 6. Reward hacking
    hacking_data = demonstrate_reward_hacking()
    fig = plot_reward_hacking(hacking_data)
    artifacts.append(("reward_hacking", fig))

    # 7. KL penalty trade-off
    kl_data = demonstrate_kl_penalty_effect()
    fig = plot_kl_penalty_tradeoff(kl_data)
    artifacts.append(("kl_penalty_tradeoff", fig))

    print(f"  Generated {len(artifacts)} visualization artifacts:")
    for name, fig_obj in artifacts:
        print(f"    - {name}.png")
        save_figure_if_requested(fig_obj, name, save_dir)


# ── Main ──────────────────────────────────────────────────────────────────


def main() -> None:
    args = parse_args()
    rng = np.random.default_rng(42)

    print("=" * 72)
    print("  WEEK 2: PRE-TRAINING, ALIGNMENT & THE LLM TRAINING PIPELINE")
    print("=" * 72)

    demo_cross_entropy(rng)
    demo_lr_schedule()
    demo_compute_estimation()
    demo_sft(rng)
    demo_reward_model(rng)
    demo_reward_hacking()
    demo_rlhf(rng)
    demo_kl_penalty()
    demo_dpo(rng)
    demo_constitutional(rng)
    demo_rlaif(rng)
    demo_alignment_comparison()
    demo_visualizations(args.save_dir, rng)

    print(f"\n{'=' * 72}")
    print("  DEMONSTRATION COMPLETE")
    print(f"{'=' * 72}")
    print()
    print("  Week 2 Key Takeaways:")
    print("  1. Pre-training minimizes cross-entropy → predicts next token")
    print("  2. SFT masks the loss to response tokens, teaching instruction following")
    print("  3. Perplexity = exp(loss): intuitive measure of model uncertainty")
    print("  4. Chinchilla: compute-optimal training balances model size and data")
    print("  5. Reward modelling uses Bradley-Terry: P(w>l) = sigma(r_w - r_l)")
    print("  6. RLHF = maximize reward - β·KL(π || π_ref)")
    print("  7. Over-optimizing a proxy reward causes reward hacking")
    print("  8. DPO eliminates the explicit reward model via a closed-form trick")
    print("  9. Constitutional AI uses principles for multi-objective alignment")
    print("  10. RLAIF generates preference data from AI judgment, not humans")
    print()


if __name__ == "__main__":
    main()
