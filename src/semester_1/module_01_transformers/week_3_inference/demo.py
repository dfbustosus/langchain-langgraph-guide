"""Week 3 demonstration: Scaling Laws, Tokenization & Inference.

Run from the repository root::

    python -m src.semester_1.module_01_transformers.week_3_inference.demo
    python -m src.semester_1.module_01_transformers.week_3_inference.demo \
        --save-dir outputs/week_3_visualizations
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
from typing import TYPE_CHECKING

import matplotlib.pyplot as plt

from src.semester_1.module_01_transformers.week_3_inference.decoding import (
    beam_search,
    compare_decoding_strategies,
    greedy_decode,
    sample_with_temperature,
)
from src.semester_1.module_01_transformers.week_3_inference.moe import (
    MoEConfig,
    init_moe_params,
    moe_forward,
)
from src.semester_1.module_01_transformers.week_3_inference.profiling import (
    InferenceRequest,
    benchmark_decoding_latency,
    benchmark_provider_inference,
    simulate_continuous_batching,
)
from src.semester_1.module_01_transformers.week_3_inference.scaling import (
    chinchilla_scaling_law,
    compare_scaling_predictions,
    compute_optimal_allocation,
    emergent_ability_curve,
    fit_scaling_law,
    kaplan_scaling_law,
    power_law,
)
from src.semester_1.module_01_transformers.week_3_inference.speculative import (
    acceptance_rate,
    expected_speedup,
    speculative_decode,
)
from src.semester_1.module_01_transformers.week_3_inference.tokenization import (
    BPETokenizer,
    analyze_vocabulary,
    compare_tokenizer_families,
)
from src.semester_1.module_01_transformers.week_3_inference.visualization import (
    plot_bpe_vocab_growth,
    plot_decoding_comparison,
    plot_emergent_abilities,
    plot_expert_utilization,
    plot_scaling_laws,
    plot_speculative_speedup,
    plot_temperature_effect,
)
from src.semester_1.module_01_transformers.week_4_apis.models import MODEL_REGISTRY

if TYPE_CHECKING:
    from matplotlib.figure import Figure


# ── CLI ───────────────────────────────────────────────────────────────────


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Week 3 Demo")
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


# ── Helpers ───────────────────────────────────────────────────────────────


def section_header(num: int, title: str) -> None:
    print(f"\n{'=' * 72}")
    print(f"  {num}. {title}")
    print(f"{'=' * 72}\n")


# ── Demo sections ─────────────────────────────────────────────────────────


def demo_power_law() -> None:
    section_header(1, "POWER-LAW SCALING")

    x = np.logspace(6, 12, 7)
    y = power_law(x, a=1e6, alpha=0.076)
    print("  Parameter count -> Loss (power law y = a*x^{-alpha})")
    for xi, yi in zip(x, y, strict=True):
        print(f"    N = {xi:.2e}  →  L = {float(yi):.6f}")

    # Verify log-linearity
    a_fit, alpha_fit = fit_scaling_law(x, y)
    print(f"\n  Fitted back: a = {a_fit:.4e}, alpha = {alpha_fit:.6f}")


def demo_kaplan_chinchilla() -> None:
    section_header(2, "KAPLAN vs CHINCHILLA SCALING LAWS")

    params = np.logspace(8, 12, 6)
    tokens = params * 20  # 20 tokens per param

    comparisons = compare_scaling_predictions(params, tokens)
    print(f"  {'Params':>12s}  {'Tokens':>12s}  {'Kaplan':>10s}  {'Chinchilla':>12s}")
    print(f"  {'-' * 50}")
    for c in comparisons:
        print(
            f"  {c.params:>12.2e}  {c.tokens:>12.2e}"
            f"  {c.kaplan_loss:>10.4f}  {c.chinchilla_loss:>12.4f}"
        )


def demo_compute_optimal() -> None:
    section_header(3, "COMPUTE-OPTIMAL ALLOCATION (CHINCHILLA)")

    budgets = [1e18, 1e20, 1e22, 1e24]
    print(f"  {'Budget (FLOPs)':>16s}  {'N*':>12s}  {'D*':>12s}  {'Loss':>8s}  {'D/N':>6s}")
    print(f"  {'-' * 58}")
    for budget in budgets:
        r = compute_optimal_allocation(budget)
        print(
            f"  {budget:>16.2e}  {r.optimal_params:>12.2e}  {r.optimal_tokens:>12.2e}  "
            f"{r.predicted_loss:>8.4f}  {r.tokens_per_param:>6.1f}"
        )


def demo_emergent_abilities() -> None:
    section_header(4, "EMERGENT ABILITIES")

    abilities = {
        "Arithmetic": (21.0, 3.0),
        "Chain-of-thought": (22.5, 2.5),
        "Code generation": (23.5, 2.0),
        "Multi-step reasoning": (24.5, 1.5),
    }
    lc = np.linspace(18, 28, 5)
    print(f"  {'log₁₀(FLOPs)':>14s}", end="")
    for name in abilities:
        print(f"  {name:>20s}", end="")
    print()
    print(f"  {'-' * 100}")
    for val in lc:
        print(f"  {val:>14.1f}", end="")
        for _, (thresh, steep) in abilities.items():
            score = float(emergent_ability_curve(val, threshold=thresh, steepness=steep))
            print(f"  {score:>20.4f}", end="")
        print()
    print("\n  → Abilities appear as sharp phase transitions")


def demo_bpe(rng: np.random.Generator) -> None:
    section_header(5, "BYTE PAIR ENCODING (BPE)")

    corpus = (
        "low low low low low lower lower newest newest newest newest newest "
        "newest widest widest widest the the the the the the the "
        "lower lowest"
    )
    print(f"  Corpus ({len(corpus)} chars, {len(corpus.split())} words)")

    tok = BPETokenizer()
    merges = tok.train(corpus, num_merges=15)
    print(f"  Trained with {len(merges)} merges, vocab size = {tok.vocab_size}")

    print("\n  Merge history:")
    for m in merges[:10]:
        print(f"    #{m.rank}: '{m.pair[0]}' + '{m.pair[1]}' → '{m.new_symbol}'")

    # Encoding / decoding roundtrip
    test_text = "low lower newest widest"
    ids = tok.encode(test_text)
    decoded = tok.decode(ids)
    print(f"\n  Encode: '{test_text}' → {ids}")
    print(f"  Decode: {ids} → '{decoded}'")

    stats = analyze_vocabulary(tok, corpus)
    print("\n  Vocab stats:")
    print(f"    Size: {stats.vocab_size}")
    print(f"    Mean symbol length: {stats.mean_symbol_length:.2f}")
    print(f"    Max symbol length: {stats.max_symbol_length}")
    print(f"    Compression ratio: {stats.compression_ratio:.2f} chars/token")


def demo_tokenizer_comparison() -> None:
    section_header(6, "TOKENIZER FAMILY COMPARISON")

    texts = [
        "Transformers compress repeated subwords efficiently.",
        "RAG systems need accurate token budgeting across providers.",
    ]
    comparisons = compare_tokenizer_families(texts, num_merges=30)
    for comp in comparisons:
        print(f"  Text: {comp.text}")
        for family, count in comp.token_counts.items():
            cpt = comp.chars_per_token[family]
            print(f"    {family.value:<20s} count={count:>3d}  chars/token={cpt:>5.2f}")
        print()


def demo_decoding(rng: np.random.Generator) -> None:
    section_header(7, "DECODING STRATEGIES")

    vocab_size = 50
    seq_len = 20
    logits = rng.normal(0, 2, (seq_len, vocab_size))

    # Greedy
    greedy_ids = greedy_decode(logits)
    print(f"  Greedy:  {list(greedy_ids[:10])} ... ({len(set(greedy_ids))} unique)")

    # Temperature sweep
    print("\n  Temperature effect on a single step:")
    single_logits = logits[0]
    for temp in [0.1, 0.5, 1.0, 2.0, 5.0]:
        tokens = [sample_with_temperature(single_logits, temp, rng) for _ in range(100)]
        unique = len(set(tokens))
        print(f"    T={temp:.1f}: {unique} unique tokens in 100 samples")

    # Strategy comparison
    print("\n  Strategy comparison:")
    results = compare_decoding_strategies(logits, k=10, p=0.9, temperature=0.8, rng=rng)
    print(f"    {'Strategy':<20s}  {'Log-Prob':>10s}  {'Unique':>7s}")
    print(f"    {'-' * 40}")
    for r in results:
        print(f"    {r.strategy:<20s}  {r.log_prob:>10.2f}  {r.num_unique_tokens:>7d}")


def demo_beam_search(rng: np.random.Generator) -> None:
    section_header(8, "BEAM SEARCH")

    vocab_size = 10
    beam_width = 3
    max_steps = 5

    # Deterministic logits function
    def logits_fn(tokens: list[int]) -> np.ndarray:
        return rng.normal(0, 1, (vocab_size,))

    results = beam_search(logits_fn, beam_width, max_steps, vocab_size)
    print(f"  Beam width: {beam_width}, max steps: {max_steps}, vocab: {vocab_size}")
    print(f"  Top {beam_width} hypotheses:")
    for i, h in enumerate(results):
        print(f"    #{i + 1}: tokens={h.token_ids}, log_prob={h.log_prob:.4f}")


def demo_moe(rng: np.random.Generator) -> None:
    section_header(9, "MIXTURE OF EXPERTS (MoE)")

    config = MoEConfig(num_experts=8, top_k=2, d_model=32, d_ff=64, aux_loss_weight=0.01)
    params = init_moe_params(config, rng)

    num_tokens = 50
    x = rng.normal(0, 1, (num_tokens, config.d_model))
    result = moe_forward(x, params, config)

    print(
        f"  Config: {config.num_experts} experts, top-{config.top_k}, "
        f"d_model={config.d_model}, d_ff={config.d_ff}"
    )
    print(f"  Input: ({num_tokens}, {config.d_model})")
    print(f"  Output: {result.output.shape}")
    print(f"  Auxiliary loss: {result.aux_loss:.6f}")

    print("\n  Expert utilization:")
    for i, u in enumerate(result.expert_utilization):
        bar = "█" * int(u * 100)
        print(f"    Expert {i}: {float(u):.3f} {bar}")

    uniform = 1.0 / config.num_experts
    print(f"  Ideal (uniform): {uniform:.3f}")
    min_util = max(np.min(result.expert_utilization), 1e-8)
    imbalance = float(np.max(result.expert_utilization) / min_util)
    print(f"  Max/min ratio: {imbalance:.2f}")


def demo_speculative(rng: np.random.Generator) -> None:
    section_header(10, "SPECULATIVE DECODING")

    vocab_size = 100
    draft_length = 5

    # Similar distributions (good draft model)
    alpha_param = 5.0
    draft_probs = rng.dirichlet(np.ones(vocab_size) * alpha_param, size=draft_length)
    target_probs = rng.dirichlet(np.ones(vocab_size) * alpha_param, size=draft_length)
    draft_tokens = np.array(
        [int(rng.choice(vocab_size, p=draft_probs[i])) for i in range(draft_length)]
    )

    result = speculative_decode(draft_probs, target_probs, draft_tokens, rng)
    alpha = acceptance_rate(draft_probs, target_probs)

    print(f"  Draft length: {draft_length}")
    print(f"  Accepted: {result.num_accepted}/{draft_length}")
    print(f"  Expected acceptance rate: {alpha:.4f}")

    # Speedup analysis
    print("\n  Speedup estimates (cost_ratio=0.1):")
    print(f"    {'alpha':>6s}  {'K=3':>8s}  {'K=5':>8s}  {'K=8':>8s}  {'K=12':>8s}")
    print(f"    {'-' * 38}")
    for a in [0.5, 0.7, 0.8, 0.9, 0.95]:
        speeds = [expected_speedup(a, k, 0.1) for k in [3, 5, 8, 12]]
        print(f"    {a:>6.2f}  " + "  ".join(f"{s:>8.2f}" for s in speeds))

    print("\n  → Higher acceptance rate and longer drafts increase speedup")
    print("    → But speedup plateaus because draft overhead also grows")


def demo_inference_profiling(rng: np.random.Generator) -> None:
    section_header(11, "INFERENCE LATENCY & COST PROFILING")

    logits = rng.normal(0, 2, (32, 128))
    local = benchmark_decoding_latency(logits, num_runs=100, rng=rng)
    print("  Local decoding micro-benchmarks:")
    print(f"    {'Strategy':<12s} {'Mean ms':>10s} {'P95 ms':>10s} {'Tok/s':>12s}")
    print(f"    {'-' * 48}")
    for local_row in local:
        print(
            f"    {local_row.strategy:<12s} {local_row.mean_latency_ms:>10.4f} "
            f"{local_row.p95_latency_ms:>10.4f} {local_row.tokens_per_second:>12.1f}"
        )

    models = [
        MODEL_REGISTRY["gpt-4o-mini"],
        MODEL_REGISTRY["claude-haiku-3-5"],
        MODEL_REGISTRY["gemini-2.0-flash"],
        MODEL_REGISTRY["llama3.3:70b"],
    ]
    provider_rows = benchmark_provider_inference(models, prompt_tokens=1500, output_tokens=400)
    print("\n  Estimated provider benchmark (1500 prompt / 400 output):")
    print(
        f"    {'Model':<20s} {'TTFT ms':>10s} {'Tok/s':>10s} {'End-to-end ms':>14s} {'Cost':>10s}"
    )
    print(f"    {'-' * 74}")
    for provider_row in provider_rows:
        print(
            f"    {provider_row.model_id:<20s} {provider_row.estimated_ttft_ms:>10.1f} "
            f"{provider_row.estimated_tokens_per_second:>10.1f} "
            f"{provider_row.estimated_end_to_end_ms:>14.1f} "
            f"${provider_row.estimated_cost_usd:>9.5f}"
        )


def demo_continuous_batching() -> None:
    section_header(12, "CONTINUOUS BATCHING")

    clustered_requests = [
        InferenceRequest(arrival_time_ms=0.0, prompt_tokens=800, output_tokens=120),
        InferenceRequest(arrival_time_ms=1.5, prompt_tokens=600, output_tokens=90),
        InferenceRequest(arrival_time_ms=3.0, prompt_tokens=700, output_tokens=150),
        InferenceRequest(arrival_time_ms=14.0, prompt_tokens=500, output_tokens=80),
    ]
    serial = simulate_continuous_batching(clustered_requests, max_batch_size=1)
    batched = simulate_continuous_batching(clustered_requests, max_batch_size=4)

    print("  Serial serving vs continuous batching:")
    print(
        f"    Mean latency: {serial.mean_latency_ms:8.2f} ms  -> {batched.mean_latency_ms:8.2f} ms"
    )
    print(
        f"    Throughput:   {serial.throughput_tokens_per_second:8.2f} tok/s "
        f"-> {batched.throughput_tokens_per_second:8.2f} tok/s"
    )
    print(f"    Mean batch size observed: {batched.mean_batch_size:.2f}")


def demo_visualizations(save_dir: str | None, rng: np.random.Generator) -> None:
    section_header(13, "VISUALIZATION ARTIFACTS")

    artifacts: list[tuple[str, Figure]] = []

    # 1. Scaling laws
    param_range = np.logspace(8, 12, 20)
    tokens_range = param_range * 20
    k_losses = np.array(
        [float(kaplan_scaling_law(n, d)) for n, d in zip(param_range, tokens_range, strict=True)]
    )
    c_losses = np.array(
        [
            float(chinchilla_scaling_law(n, d))
            for n, d in zip(param_range, tokens_range, strict=True)
        ]
    )
    fig = plot_scaling_laws(param_range, k_losses, c_losses)
    artifacts.append(("scaling_laws", fig))

    # 2. Emergent abilities
    lc = np.linspace(18, 28, 100)
    abilities_data: dict[str, np.ndarray] = {
        "Arithmetic": emergent_ability_curve(lc, 21.0, 3.0),
        "Chain-of-thought": emergent_ability_curve(lc, 22.5, 2.5),
        "Code generation": emergent_ability_curve(lc, 23.5, 2.0),
    }
    fig = plot_emergent_abilities(lc, abilities_data)
    artifacts.append(("emergent_abilities", fig))

    # 3. BPE vocab growth
    corpus = "the the the cat cat sat sat sat on on the the mat mat mat"
    steps_list: list[int] = []
    sizes_list: list[int] = []
    for n_merges in range(0, 16):
        tok = BPETokenizer()
        tok.train(corpus, num_merges=n_merges)
        steps_list.append(n_merges)
        sizes_list.append(tok.vocab_size)
    fig = plot_bpe_vocab_growth(steps_list, sizes_list)
    artifacts.append(("bpe_vocab_growth", fig))

    # 4. Decoding comparison
    logits_seq = rng.normal(0, 2, (15, 30))
    dec_results = compare_decoding_strategies(logits_seq, rng=rng)
    fig = plot_decoding_comparison(
        [r.strategy for r in dec_results],
        [r.log_prob for r in dec_results],
        [r.num_unique_tokens for r in dec_results],
    )
    artifacts.append(("decoding_comparison", fig))

    # 5. Temperature effect
    temps = np.linspace(0.1, 5.0, 30)
    test_logits = rng.normal(0, 2, (50,))
    entropies: list[float] = []
    for t in temps:
        scaled = test_logits / t
        probs = np.exp(scaled - np.max(scaled))
        probs /= probs.sum()
        ent = -float(np.sum(probs * np.log(probs + 1e-12)))
        entropies.append(ent)
    fig = plot_temperature_effect(temps, np.array(entropies))
    artifacts.append(("temperature_effect", fig))

    # 6. MoE expert utilization
    config = MoEConfig(num_experts=8, top_k=2, d_model=32, d_ff=64)
    params = init_moe_params(config, rng)
    x_moe = rng.normal(0, 1, (100, config.d_model))
    moe_result = moe_forward(x_moe, params, config)
    fig = plot_expert_utilization(moe_result.expert_utilization)
    artifacts.append(("expert_utilization", fig))

    # 7. Speculative speedup
    alphas = np.linspace(0, 1, 50)
    draft_lengths = [3, 5, 8, 12]
    speedup_data: dict[int, np.ndarray] = {}
    for dl in draft_lengths:
        speedup_data[dl] = np.array([expected_speedup(a, dl, 0.1) for a in alphas])
    fig = plot_speculative_speedup(alphas, draft_lengths, speedup_data)
    artifacts.append(("speculative_speedup", fig))

    print(f"  Generated {len(artifacts)} visualization artifacts:")
    for name, fig_obj in artifacts:
        print(f"    - {name}.png")
        save_figure_if_requested(fig_obj, name, save_dir)


# ── Main ──────────────────────────────────────────────────────────────────


def main() -> None:
    args = parse_args()
    rng = np.random.default_rng(42)

    print("=" * 72)
    print("  Week 3: Scaling Laws, Tokenization & Inference")
    print("  From-scratch implementations in NumPy")
    print("=" * 72)

    demo_power_law()
    demo_kaplan_chinchilla()
    demo_compute_optimal()
    demo_emergent_abilities()
    demo_bpe(rng)
    demo_tokenizer_comparison()
    demo_decoding(rng)
    demo_beam_search(rng)
    demo_moe(rng)
    demo_speculative(rng)
    demo_inference_profiling(rng)
    demo_continuous_batching()
    demo_visualizations(args.save_dir, rng)

    print(f"\n{'=' * 72}")
    print("  Week 3 demo complete.")
    print(f"{'=' * 72}")


if __name__ == "__main__":
    main()
