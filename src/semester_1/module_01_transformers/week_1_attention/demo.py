"""Week 1 Lecture Demonstration: Attention Mechanisms & the Transformer.

Run this script to walk through all Week 1 concepts with live output.
Designed for live classroom demonstration during Thursday/Friday lab sessions.

Usage:
    python -m src.semester_1.module_01_transformers.week_1_attention.demo
    python -m src.semester_1.module_01_transformers.week_1_attention.demo \
        --save-dir outputs/week_1_visualizations

Sections:
    1. Scaled Dot-Product Attention — the core mechanism
    2. Why Scaling Matters — the 1/sqrt(d_k) insight
    3. Causal Masking — enforcing autoregressive property
    4. Multi-Head Attention — parallel attention subspaces
    5. Positional Encoding — injecting order information
    6. Full Decoder — assembling a minimal Transformer
    7. Parameter Counting — understanding model size
    8. Scaling Analysis — O(n^2) empirically demonstrated
    9. Cross-Attention — encoder-decoder architecture
   10. Rotary Position Embeddings (RoPE) — modern position encoding
   11. KV-Cache — efficient autoregressive inference
   12. Grouped Query Attention (GQA/MQA) — production attention variants
    13. Visualization Artifacts — attention and positional plots
"""

import argparse
from pathlib import Path
from typing import TypedDict

import numpy as np
from matplotlib.figure import Figure

from src.semester_1.module_01_transformers.week_1_attention.attention import (
    AttentionOutput,
    create_causal_mask,
    init_multi_head_attention_params,
    multi_head_attention,
    scaled_dot_product_attention,
    softmax,
)
from src.semester_1.module_01_transformers.week_1_attention.positional import (
    relative_position_bias,
    sinusoidal_positional_encoding,
)
from src.semester_1.module_01_transformers.week_1_attention.profiling import (
    estimate_attention_flops,
    estimate_attention_memory,
    profile_attention_scaling,
    profile_decoder_scaling,
)
from src.semester_1.module_01_transformers.week_1_attention.transformer import (
    count_parameters,
    init_transformer_decoder_params,
    transformer_decoder,
)
from src.semester_1.module_01_transformers.week_1_attention.visualization import (
    plot_attention_weights,
    plot_multi_head_attention,
    plot_positional_encoding,
    plot_positional_similarity,
    plot_scaling_effect,
)


class DecoderConfig(TypedDict):
    name: str
    layers: int
    d_model: int
    d_ff: int


SEPARATOR = "=" * 72


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for the demo runner."""
    parser = argparse.ArgumentParser(
        description="Run the Week 1 Transformer and attention demonstration."
    )
    parser.add_argument(
        "--save-dir",
        type=Path,
        default=None,
        help="Optional directory where visualization PNGs will be written.",
    )
    return parser.parse_args()


def section(title: str) -> None:
    print(f"\n{SEPARATOR}")
    print(f"  {title}")
    print(SEPARATOR)


def save_figure_if_requested(
    figure: Figure,
    save_dir: Path | None,
    filename: str,
) -> None:
    """Persist a matplotlib figure to disk when a save directory is provided."""
    if save_dir is None:
        return

    import matplotlib.pyplot as plt

    save_dir.mkdir(parents=True, exist_ok=True)
    figure.savefig(save_dir / filename, dpi=200, bbox_inches="tight")
    plt.close(figure)


def demo_scaled_dot_product_attention() -> None:
    """Demonstrate the core attention mechanism."""
    section("1. SCALED DOT-PRODUCT ATTENTION")

    print("""
    Attention(Q, K, V) = softmax(Q @ K^T / sqrt(d_k)) @ V

    This is the fundamental operation of the Transformer. Each query
    computes a weighted average of values, where the weights come from
    the compatibility (dot product) between queries and keys.
    """)

    rng = np.random.default_rng(42)

    # Small example for clarity
    seq_len = 4
    d_k = 8
    d_v = 8

    q = rng.standard_normal((1, seq_len, d_k))
    k = rng.standard_normal((1, seq_len, d_k))
    v = rng.standard_normal((1, seq_len, d_v))

    result: AttentionOutput = scaled_dot_product_attention(q, k, v)

    print(f"  Input shapes: Q={q.shape}, K={k.shape}, V={v.shape}")
    print(f"  Output shape: {result.output.shape}")
    print(f"  Weights shape: {result.weights.shape}")
    print()
    print("  Attention weights (each row sums to 1.0):")
    for i in range(seq_len):
        weights_str = "  ".join(f"{w:.3f}" for w in result.weights[0, i])
        row_sum = np.sum(result.weights[0, i])
        print(f"    Position {i}: [{weights_str}]  sum={row_sum:.6f}")


def demo_scaling_importance() -> None:
    """Show why the 1/sqrt(d_k) scaling factor is critical."""
    section("2. WHY SCALING BY 1/sqrt(d_k) MATTERS")

    print("""
    Without scaling, the variance of dot products grows with d_k.
    This pushes softmax into saturation, producing near-one-hot
    distributions with vanishing gradients.
    """)

    rng = np.random.default_rng(42)
    seq_len = 16

    print(
        f"  {'d_k':>6}  {'Var(unscaled)':>15}  {'Var(scaled)':>13}  "
        f"{'Entropy(unsc)':>14}  {'Entropy(scaled)':>16}"
    )
    print("  " + "-" * 70)

    for d_k in [4, 16, 64, 256, 1024]:
        q = rng.standard_normal((100, seq_len, d_k))
        k = rng.standard_normal((100, seq_len, d_k))

        scores_unscaled = np.matmul(q, k.swapaxes(-2, -1))
        scores_scaled = scores_unscaled / np.sqrt(d_k)

        var_unscaled = np.var(scores_unscaled)
        var_scaled = np.var(scores_scaled)

        weights_unscaled = softmax(scores_unscaled)
        weights_scaled = softmax(scores_scaled)

        ent_unscaled = float(
            np.mean(-np.sum(weights_unscaled * np.log(weights_unscaled + 1e-10), axis=-1))
        )
        ent_scaled = float(
            np.mean(-np.sum(weights_scaled * np.log(weights_scaled + 1e-10), axis=-1))
        )

        print(
            f"  {d_k:>6}  {var_unscaled:>15.2f}  {var_scaled:>13.4f}  "
            f"{ent_unscaled:>14.4f}  {ent_scaled:>16.4f}"
        )

    max_ent = np.log(seq_len)
    print(f"\n  Max possible entropy (uniform): ln({seq_len}) = {max_ent:.4f}")
    print("  Note: As d_k grows, unscaled entropy drops to ~0 (one-hot attention)")


def demo_causal_masking() -> None:
    """Demonstrate causal (autoregressive) masking."""
    section("3. CAUSAL MASKING")

    print("""
    In autoregressive generation, position i can only attend to positions <= i.
    The causal mask sets future positions to -inf before softmax.
    """)

    mask = create_causal_mask(5)
    print("  Causal mask (5x5):")
    for i in range(5):
        row = "  ".join(f"{v:>6.1f}" if np.isfinite(v) else "  -inf" for v in mask[i])
        print(f"    [{row}]")

    # Show the effect on attention weights
    rng = np.random.default_rng(42)
    q = rng.standard_normal((1, 5, 8))
    k = rng.standard_normal((1, 5, 8))
    v = rng.standard_normal((1, 5, 8))

    result_no_mask = scaled_dot_product_attention(q, k, v)
    result_masked = scaled_dot_product_attention(q, k, v, mask=mask)

    print("\n  Attention weights WITHOUT mask:")
    for i in range(5):
        row = "  ".join(f"{w:.3f}" for w in result_no_mask.weights[0, i])
        print(f"    Position {i}: [{row}]")

    print("\n  Attention weights WITH causal mask:")
    for i in range(5):
        row = "  ".join(f"{w:.3f}" for w in result_masked.weights[0, i])
        print(f"    Position {i}: [{row}]")
    print("  Note: Future positions (upper triangle) are zeroed out")


def demo_multi_head_attention() -> None:
    """Demonstrate multi-head attention and how heads specialize."""
    section("4. MULTI-HEAD ATTENTION")

    print("""
    Multi-head attention runs h parallel attention operations, each on a
    d_k = d_model/h dimensional projection. This allows the model to jointly
    attend to information from different representation subspaces.
    """)

    rng = np.random.default_rng(42)
    d_model = 32
    num_heads = 4
    seq_len = 6

    x = rng.standard_normal((1, seq_len, d_model))
    params = init_multi_head_attention_params(d_model, rng)

    result = multi_head_attention(x, x, x, params, num_heads)

    print(f"  d_model={d_model}, num_heads={num_heads}, d_k={d_model // num_heads}")
    print(f"  Input shape: {x.shape}")
    print(f"  Output shape: {result.output.shape}")
    print(f"  Head weights shape: {result.head_weights.shape}")

    print("\n  Per-head attention patterns (argmax of each row):")
    for h in range(num_heads):
        argmaxes = [np.argmax(result.head_weights[0, h, i]) for i in range(seq_len)]
        print(f"    Head {h}: {argmaxes}  (each query's strongest key)")

    # Measure head diversity
    print("\n  Head diversity (max diff between heads):")
    for i in range(num_heads):
        for j in range(i + 1, num_heads):
            diff = np.max(np.abs(result.head_weights[0, i] - result.head_weights[0, j]))
            print(f"    Head {i} vs Head {j}: max_diff = {diff:.4f}")


def demo_positional_encoding() -> None:
    """Demonstrate sinusoidal positional encoding properties."""
    section("5. SINUSOIDAL POSITIONAL ENCODING")

    print("""
    PE(pos, 2i)   = sin(pos / 10000^(2i/d_model))
    PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))

    Key property: PE(pos+k) can be expressed as a linear function of PE(pos),
    enabling the model to learn relative positions.
    """)

    d_model = 64
    seq_len = 20

    encoding = sinusoidal_positional_encoding(seq_len, d_model)

    print(f"  Shape: {encoding.shape}")
    print(f"  Value range: [{encoding.min():.4f}, {encoding.max():.4f}]")

    norms = np.linalg.norm(encoding, axis=-1)
    print(f"  L2 norms: mean={norms.mean():.4f}, std={norms.std():.6f}")
    print(f"  Expected norm: sqrt(d_model/2) = {np.sqrt(d_model / 2):.4f}")

    # Demonstrate translation invariance via dot products
    bias = relative_position_bias(encoding)

    print("\n  Similarity at distance d (averaged over positions):")
    for d in [0, 1, 2, 5, 10, 15]:
        sims = [bias[i, i + d] for i in range(seq_len - d)]
        mean_sim = np.mean(sims)
        std_sim = np.std(sims)
        print(f"    d={d:>2}: mean={mean_sim:>8.4f}, std={std_sim:.6f}")
    print("  Note: Low std confirms translation invariance")


def demo_full_decoder() -> None:
    """Demonstrate a complete Transformer decoder forward pass."""
    section("6. FULL TRANSFORMER DECODER")

    print("""
    A Transformer decoder stacks N identical blocks, each containing:
      1. Pre-LayerNorm + Masked Multi-Head Self-Attention + Residual
      2. Pre-LayerNorm + Position-wise Feed-Forward Network + Residual
    Followed by a final layer normalization.
    """)

    rng = np.random.default_rng(42)
    d_model = 64
    d_ff = 256
    num_heads = 4
    num_layers = 3
    seq_len = 8

    # Create input: random embeddings + positional encoding
    embeddings = rng.standard_normal((1, seq_len, d_model))
    pos_enc = sinusoidal_positional_encoding(seq_len, d_model)
    x = embeddings + pos_enc[np.newaxis, :, :]

    params = init_transformer_decoder_params(num_layers, d_model, d_ff, rng)
    result = transformer_decoder(x, params, num_heads)

    print(f"  Config: {num_layers} layers, d_model={d_model}, d_ff={d_ff}, heads={num_heads}")
    print(f"  Input shape:  {x.shape}")
    print(f"  Output shape: {result.output.shape}")
    print(f"  Attention weight tensors: {len(result.layer_attention_weights)}")

    # Show attention pattern evolution across layers
    print("\n  Attention entropy by layer and head (higher = more distributed):")
    for layer_idx, weights in enumerate(result.layer_attention_weights):
        entropies = []
        for h in range(num_heads):
            ent = float(np.mean(-np.sum(weights[0, h] * np.log(weights[0, h] + 1e-10), axis=-1)))
            entropies.append(ent)
        ent_str = "  ".join(f"H{h}={e:.3f}" for h, e in enumerate(entropies))
        print(f"    Layer {layer_idx}: {ent_str}")


def demo_parameter_counting() -> None:
    """Show parameter count formulas for Transformer models."""
    section("7. PARAMETER COUNTING")

    print("""
    Understanding parameter count is essential for capacity planning.
    For a decoder block with d_model=d, d_ff=4d, and h heads:
      - Attention: 4 * d^2 (W_Q, W_K, W_V, W_O)
      - FFN: 2 * d * 4d + d + 4d = 8d^2 + 5d
      - LayerNorm (x2): 4d
      - Per-block total: ~12 * d^2
    """)

    rng = np.random.default_rng(42)

    configs: list[DecoderConfig] = [
        {"name": "Tiny (demo)", "layers": 2, "d_model": 64, "d_ff": 256},
        {"name": "Small", "layers": 6, "d_model": 256, "d_ff": 1024},
        {"name": "Medium", "layers": 12, "d_model": 512, "d_ff": 2048},
        {"name": "GPT-2 Small", "layers": 12, "d_model": 768, "d_ff": 3072},
        {"name": "GPT-2 Medium", "layers": 24, "d_model": 1024, "d_ff": 4096},
    ]

    print(f"  {'Config':<18} {'Layers':>6} {'d_model':>8} {'d_ff':>6} {'Params':>12}")
    print("  " + "-" * 55)

    for cfg in configs:
        params = init_transformer_decoder_params(cfg["layers"], cfg["d_model"], cfg["d_ff"], rng)
        counts = count_parameters(params)
        total = counts["total"]
        if total >= 1_000_000:
            param_str = f"{total / 1_000_000:.1f}M"
        elif total >= 1_000:
            param_str = f"{total / 1_000:.1f}K"
        else:
            param_str = str(total)
        print(
            f"  {cfg['name']:<18} {cfg['layers']:>6} {cfg['d_model']:>8} "
            f"{cfg['d_ff']:>6} {param_str:>12}"
        )


def demo_scaling_analysis() -> None:
    """Demonstrate O(n^2) scaling of attention empirically."""
    section("8. SCALING ANALYSIS: O(n^2) EMPIRICALLY")

    print("""
    Self-attention has O(n^2 * d) complexity. Doubling the sequence length
    should quadruple the computation. This is why long-context models
    are expensive and why FlashAttention matters.
    """)

    d_model = 64
    num_heads = 4

    print("  Estimated FLOPs and memory (d_model=64):")
    print(f"  {'seq_len':>8}  {'FLOPs':>12}  {'Memory (MB)':>12}  {'FLOPs ratio':>12}")
    print("  " + "-" * 50)

    prev_flops = None
    for seq_len in [32, 64, 128, 256, 512, 1024]:
        flops = estimate_attention_flops(seq_len, d_model)
        memory = estimate_attention_memory(seq_len, d_model, num_heads)
        ratio = f"{flops / prev_flops:.2f}x" if prev_flops else "-"
        print(f"  {seq_len:>8}  {flops:>12,}  {memory / (1024 * 1024):>12.2f}  {ratio:>12}")
        prev_flops = flops

    print("\n  Note: FLOPs ratio approaches 4x as n grows (n^2 dominates)")

    # Empirical latency
    print("\n  Empirical latency measurements:")
    profiles = profile_attention_scaling(
        seq_lengths=[32, 64, 128, 256],
        d_model=d_model,
        num_heads=num_heads,
    )

    print(f"  {'seq_len':>8}  {'Latency (ms)':>14}  {'Ratio':>8}")
    print("  " + "-" * 34)
    prev_lat = None
    for p in profiles:
        ratio = f"{p.latency.mean_ms / prev_lat:.2f}x" if prev_lat else "-"
        print(f"  {p.seq_len:>8}  {p.latency.mean_ms:>11.3f} ms  {ratio:>8}")
        prev_lat = p.latency.mean_ms

    # Decoder scaling
    print("\n  Decoder latency by depth (seq_len=32, d_model=64):")
    dec_profiles = profile_decoder_scaling(
        num_layers_list=[1, 2, 4, 6],
        d_model=d_model,
        d_ff=d_model * 4,
        num_heads=num_heads,
        seq_len=32,
    )
    print(f"  {'Layers':>8}  {'Params':>10}  {'Latency (ms)':>14}")
    print("  " + "-" * 36)
    for decoder_profile in dec_profiles:
        print(
            f"  {decoder_profile['num_layers']:>8}  {decoder_profile['total_params']:>10,}  "
            f"{decoder_profile['latency_ms']:>11.3f} ms"
        )
    print("  Note: Latency scales linearly with depth (sequential layers)")


def demo_cross_attention() -> None:
    """Demonstrate cross-attention and the encoder-decoder architecture."""
    section("9. CROSS-ATTENTION (ENCODER-DECODER)")

    print("""
    In encoder-decoder models (T5, BART, Whisper), the decoder attends
    to the encoder output via cross-attention:

        Q = decoder_hidden @ W_Q    (from decoder)
        K = encoder_output @ W_K    (from encoder)
        V = encoder_output @ W_V    (from encoder)
        CrossAttn = softmax(Q @ K^T / sqrt(d_k)) @ V

    Key difference from self-attention: Q and K/V come from DIFFERENT sequences.
    No causal mask — decoder can attend to ALL encoder positions.
    """)

    from src.semester_1.module_01_transformers.week_1_attention.attention import (
        create_causal_mask,
        init_multi_head_attention_params,
    )
    from src.semester_1.module_01_transformers.week_1_attention.cross_attention import (
        cross_attention,
        encoder_block,
        encoder_decoder_block,
        init_encoder_decoder_block_params,
    )
    from src.semester_1.module_01_transformers.week_1_attention.transformer import (
        init_decoder_block_params,
    )

    rng = np.random.default_rng(42)
    d_model = 32
    num_heads = 4
    seq_enc = 10  # Source (e.g., English sentence)
    seq_dec = 6  # Target (e.g., French translation in progress)

    # Simulate encoder
    encoder_input = rng.standard_normal((1, seq_enc, d_model))
    enc_params = init_decoder_block_params(d_model, d_model * 4, rng)
    enc_output = encoder_block(encoder_input, enc_params, num_heads)

    print(f"  Encoder: input ({seq_enc} tokens) → output ({seq_enc} tokens)")
    print(f"  Decoder: generating {seq_dec} tokens, attending to encoder")

    # Cross-attention: decoder queries attend to encoder keys/values
    decoder_hidden = rng.standard_normal((1, seq_dec, d_model))
    cross_params = init_multi_head_attention_params(d_model, rng)
    result = cross_attention(decoder_hidden, enc_output, enc_output, cross_params, num_heads)

    print(f"\n  Cross-attention output shape: {result.output.shape}")
    print(f"  Weight matrix shape: {result.head_weights.shape}")
    print(f"    → Each of {seq_dec} decoder positions attends to all {seq_enc} encoder positions")

    print("\n  Cross-attention weights (Head 0, decoder→encoder):")
    for i in range(seq_dec):
        top_k = np.argsort(result.head_weights[0, 0, i])[-3:][::-1]
        weights_str = ", ".join(f"enc_{j}={result.head_weights[0, 0, i, j]:.3f}" for j in top_k)
        print(f"    dec_{i} attends most to: {weights_str}")

    # Full encoder-decoder block
    print("\n  Full encoder-decoder decoder block (3 sub-layers):")
    ed_params = init_encoder_decoder_block_params(d_model, d_model * 4, rng)
    mask = create_causal_mask(seq_dec)
    ed_result = encoder_decoder_block(decoder_hidden, enc_output, ed_params, num_heads, mask)

    print(f"    Self-attn weights: {ed_result.self_attn_weights.shape} (causal)")
    print(f"    Cross-attn weights: {ed_result.cross_attn_weights.shape} (full)")
    print(f"    Output shape: {ed_result.output.shape}")


def demo_rope() -> None:
    """Demonstrate Rotary Position Embeddings."""
    section("10. ROTARY POSITION EMBEDDINGS (RoPE)")

    print("""
    RoPE (Su et al., 2021) encodes position by ROTATING query and key
    vectors in 2D subspaces. The dot product then depends ONLY on
    relative position — this is EXACT, not approximate like sinusoidal.

    Key insight: <RoPE(q, m), RoPE(k, n)> = q^T R(n-m) k
    The rotation matrices compose: R(m)^T R(n) = R(n-m)

    Used by: LLaMA, LLaMA 2/3, Mistral, Mixtral, DeepSeek, Qwen, Phi
    """)

    from src.semester_1.module_01_transformers.week_1_attention.rope import (
        apply_rope,
        compute_rope_angles,
        compute_rope_frequencies,
        verify_relative_position_property,
    )

    d_model = 32
    seq_len = 12

    # Show frequencies
    freqs = compute_rope_frequencies(d_model)
    print(f"  RoPE frequencies (d_model={d_model}, first 5 of {len(freqs)}):")
    for i in range(min(5, len(freqs))):
        wavelength = 2 * np.pi / freqs[i] if freqs[i] > 0 else float("inf")
        print(f"    dim {i * 2}-{i * 2 + 1}: freq={freqs[i]:.6f}, wavelength={wavelength:.1f}")

    # Verify norm preservation (rotation property)
    rng = np.random.default_rng(42)
    x = rng.standard_normal((1, seq_len, d_model))
    angles = compute_rope_angles(seq_len, freqs)
    x_rotated = apply_rope(x, angles)

    norms_before = np.linalg.norm(x[0], axis=-1)
    norms_after = np.linalg.norm(x_rotated[0], axis=-1)
    max_norm_diff = np.max(np.abs(norms_before - norms_after))
    print("\n  Norm preservation check (rotation is orthogonal):")
    print(f"    Max |norm_before - norm_after| = {max_norm_diff:.2e}")

    # THE KEY PROPERTY: translation invariance
    print("\n  Translation invariance verification:")
    result = verify_relative_position_property(d_model=d_model, seq_len=seq_len)
    print(f"    Max deviation from exact invariance: {float(result['max_violation']):.2e}")
    print(f"    Is translation invariant: {bool(result['is_translation_invariant'])}")

    # Compare with sinusoidal PE
    from src.semester_1.module_01_transformers.week_1_attention.positional import (
        relative_position_bias,
        sinusoidal_positional_encoding,
    )

    sin_pe = sinusoidal_positional_encoding(seq_len, d_model)
    sin_bias = relative_position_bias(sin_pe)

    # Check sinusoidal translation invariance
    sin_violations = []
    for d in range(1, seq_len):
        diag = np.diag(sin_bias, k=d)
        if len(diag) > 1:
            sin_violations.append(np.max(diag) - np.min(diag))
    max_sin_violation = max(sin_violations) if sin_violations else 0

    print("\n  Comparison — translation invariance violation:")
    print(f"    RoPE:       {float(result['max_violation']):.2e} (exact)")
    print(f"    Sinusoidal: {max_sin_violation:.2e} (approximate)")
    print("    RoPE achieves EXACT relative position encoding")


def demo_kv_cache() -> None:
    """Demonstrate KV-cache for efficient inference."""
    section("11. KV-CACHE: EFFICIENT AUTOREGRESSIVE INFERENCE")

    print("""
    Without KV-cache: recompute K, V for ALL tokens at every step → O(n^3)
    With KV-cache: store K, V, only compute new token → O(n^2) total

    The outputs are IDENTICAL — KV-caching is an optimization, not approximation.
    """)

    from src.semester_1.module_01_transformers.week_1_attention.kv_cache import (
        KVCache,
        compare_cached_vs_uncached,
        estimate_kv_cache_memory,
        multi_head_cached_attention_step,
    )

    # Correctness verification
    print("  Correctness verification (cached vs full recomputation):")
    for seq_len in [8, 16, 32]:
        result = compare_cached_vs_uncached(seq_len=seq_len, d_model=32, num_heads=4)
        print(f"    seq_len={seq_len}: max_diff = {float(result['max_diff']):.2e}")
    print("    KV-cache is mathematically EXACT ✓")

    # Cache growth visualization
    print("\n  Cache growth during generation (d_model=32, 4 heads):")
    from src.semester_1.module_01_transformers.week_1_attention.attention import (
        MultiHeadAttentionParams,
    )

    rng = np.random.default_rng(42)
    d_model = 32
    params = MultiHeadAttentionParams(
        w_q=rng.standard_normal((d_model, d_model)) * 0.02,
        w_k=rng.standard_normal((d_model, d_model)) * 0.02,
        w_v=rng.standard_normal((d_model, d_model)) * 0.02,
        w_o=rng.standard_normal((d_model, d_model)) * 0.02,
    )
    cache = KVCache()

    print(f"  {'Step':>6}  {'Cache Tokens':>14}  {'Weights Shape':>16}  {'Cache KB':>10}")
    print("  " + "-" * 50)
    for step in range(1, 11):
        x = rng.standard_normal((1, 1, d_model))
        cached_result = multi_head_cached_attention_step(x, params, 4, cache)
        assert cache.cached_keys is not None
        assert cache.cached_values is not None
        cache_bytes = cache.cached_keys.nbytes + cache.cached_values.nbytes
        print(
            f"  {step:>6}  {cache.seq_len:>14}  "
            f"{cached_result.head_weights.shape!s:>16}  {cache_bytes / 1024:>10.2f}"
        )

    # Memory estimates for real models
    print("\n  KV-cache memory for real models (fp16, batch=1, seq=4096):")
    models = [
        ("GPT-2 Small", 12, 768),
        ("LLaMA 7B", 32, 4096),
        ("LLaMA 13B", 40, 5120),
        ("LLaMA 70B", 80, 8192),
        ("GPT-4 (est.)", 120, 12288),
    ]
    header = (
        f"  {'Model':<16} {'Layers':>7} {'d_model':>8} {'Cache (GB)':>11} {'Per Token (KB)':>15}"
    )
    print(header)
    print("  " + "-" * 60)
    for name, layers, d in models:
        mem = estimate_kv_cache_memory(layers, d, seq_len=4096, dtype_bytes=2)
        print(
            f"  {name:<16} {layers:>7} {d:>8} "
            f"{mem['total_gb']:>11.2f} {mem['per_token_kb']:>15.1f}"
        )


def demo_gqa() -> None:
    """Demonstrate Grouped Query Attention and Multi-Query Attention."""
    section("12. GROUPED QUERY ATTENTION (GQA) & MULTI-QUERY ATTENTION (MQA)")

    print("""
    MHA: h query heads, h KV heads  → full KV-cache
    GQA: h query heads, g KV groups → cache reduced by h/g
    MQA: h query heads, 1 KV head   → cache reduced by h

    GQA is the industry standard: LLaMA 2 70B, LLaMA 3, Mistral, Gemma
    """)

    from src.semester_1.module_01_transformers.week_1_attention.gqa import (
        compare_attention_variants,
        grouped_query_attention,
        init_gqa_params,
        multi_query_attention,
        validate_gqa_degenerates_to_mha,
    )

    # Show that GQA(g=h) == MHA
    max_diff = validate_gqa_degenerates_to_mha(d_model=64, num_heads=8, seq_len=12)
    print(f"  GQA(g=h) vs MHA max diff: {max_diff:.2e}")
    print("  GQA with g=h degenerates to standard MHA ✓")

    # Compare variants
    print("\n  Attention variant comparison (d_model=64, h=8, seq=32):")
    results = compare_attention_variants(d_model=64, num_heads=8, seq_len=32)

    print(
        f"  {'Variant':<16} {'g':>3} {'h/g':>5} {'KV Params':>10} {'Cache (B)':>10} {'Cache ÷':>8}"
    )
    print("  " + "-" * 56)
    for name, data in results.items():
        print(
            f"  {name:<16} {data['num_kv_groups']:>3} {data['heads_per_group']:>5} "
            f"{data['kv_params']:>10,} {data['kv_cache_bytes']:>10,} "
            f"{data['cache_reduction_vs_mha']:>7}x"
        )

    # Run actual GQA computation
    rng = np.random.default_rng(42)
    d_model = 64
    num_heads = 8
    seq_len = 10

    x = rng.standard_normal((1, seq_len, d_model))

    print("\n  Live computation — output shapes and weight statistics:")
    for g_name, g in [("MHA (g=8)", 8), ("GQA (g=4)", 4), ("GQA (g=2)", 2), ("MQA (g=1)", 1)]:
        params = init_gqa_params(d_model, num_heads, g, rng)
        if g == 1:
            result = multi_query_attention(x, x, x, params, num_heads)
        else:
            result = grouped_query_attention(x, x, x, params, num_heads, g)

        # Measure head diversity within groups
        heads_per_group = num_heads // g
        mean_intra_diff = 0.0
        count = 0
        for group_start in range(0, num_heads, heads_per_group):
            for i in range(group_start, group_start + heads_per_group):
                for j in range(i + 1, group_start + heads_per_group):
                    mean_intra_diff += np.mean(
                        np.abs(result.head_weights[0, i] - result.head_weights[0, j])
                    )
                    count += 1
        mean_intra_diff = mean_intra_diff / count if count > 0 else 0

        print(
            f"    {g_name}: output={result.output.shape}, "
            f"intra-group weight diff={mean_intra_diff:.4f}"
        )

    print("\n  Note: In GQA/MQA, heads in the same group share K,V but have")
    print("  different Q projections, so weights differ (intra-group diff > 0)")


def demo_visualizations(save_dir: Path | None = None) -> None:
    """Exercise visualization utilities and optionally save their outputs."""
    section("13. VISUALIZATION ARTIFACTS")

    print("""
    Week 1 includes a plotting layer for lecture material, lab verification,
    and slide generation. This section exercises the visualization functions
    and optionally writes PNG artifacts when --save-dir is provided.
    """)

    rng = np.random.default_rng(42)
    token_labels = ["The", "model", "attends", "to", "tokens", "."]

    q = rng.standard_normal((1, len(token_labels), 8))
    k = rng.standard_normal((1, len(token_labels), 8))
    v = rng.standard_normal((1, len(token_labels), 8))
    attn_result = scaled_dot_product_attention(q, k, v)

    mha_input = rng.standard_normal((1, len(token_labels), 32))
    mha_params = init_multi_head_attention_params(32, rng)
    mha_result = multi_head_attention(mha_input, mha_input, mha_input, mha_params, num_heads=4)

    pos_encoding = sinusoidal_positional_encoding(seq_len=64, d_model=64)

    figures = [
        (
            plot_attention_weights(
                attn_result.weights[0],
                query_labels=token_labels,
                key_labels=token_labels,
                title="Scaled Dot-Product Attention Heatmap",
            ),
            "attention_weights.png",
        ),
        (
            plot_multi_head_attention(
                mha_result.head_weights[0],
                token_labels=token_labels,
            ),
            "multi_head_attention.png",
        ),
        (
            plot_positional_encoding(pos_encoding),
            "positional_encoding.png",
        ),
        (
            plot_positional_similarity(pos_encoding),
            "positional_similarity.png",
        ),
        (
            plot_scaling_effect(),
            "scaling_effect.png",
        ),
    ]

    print("  Visualization functions exercised:")
    for _, filename in figures:
        print(f"    - {filename}")

    if save_dir is None:
        print("\n  No --save-dir provided. Figures were created in memory for validation.")
        print("  To persist them, run the demo with: --save-dir outputs/week_1_visualizations")
        import matplotlib.pyplot as plt

        for figure, _ in figures:
            plt.close(figure)
        return

    for figure, filename in figures:
        save_figure_if_requested(figure, save_dir, filename)

    print(f"\n  Saved {len(figures)} visualization artifacts to: {save_dir}")


def main() -> None:
    """Run all Week 1 demonstrations."""
    args = parse_args()

    print(SEPARATOR)
    print("  WEEK 1: ATTENTION MECHANISMS & THE TRANSFORMER")
    print("  Module 1: Transformer Architecture & LLM Internals")
    print("  PhD Program: Agentic AI Engineering")
    print(SEPARATOR)

    demo_scaled_dot_product_attention()
    demo_scaling_importance()
    demo_causal_masking()
    demo_multi_head_attention()
    demo_positional_encoding()
    demo_full_decoder()
    demo_parameter_counting()
    demo_scaling_analysis()
    demo_cross_attention()
    demo_rope()
    demo_kv_cache()
    demo_gqa()
    demo_visualizations(args.save_dir)

    section("DEMONSTRATION COMPLETE")
    print("""
    Key takeaways from Week 1:

    1. Attention computes weighted averages of values, where weights come from
       query-key compatibility. The 1/sqrt(d_k) scaling is not optional.

    2. Multi-head attention lets the model attend to multiple representation
       subspaces simultaneously. Different heads learn different patterns.

    3. Causal masking enforces the autoregressive property: each position
       can only attend to earlier positions.

    4. Sinusoidal positional encodings inject order information with
       translation-invariant distance properties.

    5. Attention is O(n^2) in sequence length. This is the fundamental
       bottleneck for long-context models.

    6. A Transformer decoder stacks these components with residual connections
       and layer normalization. Parameter count scales as ~12 * d_model^2
       per layer.

    7. Cross-attention enables encoder-decoder models (T5, Whisper) by letting
       the decoder condition on a separate input sequence.

    8. RoPE encodes relative position via rotation, achieving EXACT translation
       invariance — superior to additive sinusoidal encoding. Used by LLaMA,
       Mistral, and most modern open-source LLMs.

    9. KV-cache eliminates redundant computation during autoregressive generation,
       reducing total cost from O(n^3) to O(n^2). It is mathematically exact.

   10. GQA/MQA reduce KV-cache memory by sharing K,V heads across query groups.
       GQA is the industry standard (LLaMA 2 70B, LLaMA 3, Mistral).

       11. Visualization is part of the deliverable, not decoration. Week 1 now
           generates concrete figure artifacts for attention heatmaps, positional
           structure, and scaling behavior.

    Next: Read "Attention Is All You Need" (Vaswani et al., 2017) carefully.
    Also read Su et al., "RoFormer" (2021) for RoPE.
    Come prepared to discuss on Tuesday.
    """)


if __name__ == "__main__":
    main()
