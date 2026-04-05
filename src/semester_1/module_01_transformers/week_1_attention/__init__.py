"""Week 1: Attention Mechanisms & the Transformer.

This module provides from-scratch NumPy implementations of the core attention
mechanisms introduced in "Attention Is All You Need" (Vaswani et al., 2017)
and the modern variants used in production LLMs.

All implementations are designed for mathematical clarity and educational value.
They follow the paper's notation exactly and include detailed docstrings
explaining the theory behind each operation.

Modules:
    attention: Scaled dot-product and multi-head attention
    positional: Sinusoidal positional encoding
    transformer: Minimal decoder block with layer norm and feed-forward
    cross_attention: Encoder-decoder (cross) attention mechanism
    rope: Rotary Position Embeddings (RoPE) — Su et al., 2021
    kv_cache: KV-cache for efficient autoregressive inference
    gqa: Grouped Query Attention (GQA) and Multi-Query Attention (MQA)
    visualization: Attention pattern visualization utilities
    profiling: Memory and computational cost analysis
"""

from src.semester_1.module_01_transformers.week_1_attention.attention import (
    multi_head_attention,
    scaled_dot_product_attention,
)
from src.semester_1.module_01_transformers.week_1_attention.cross_attention import (
    cross_attention,
    encoder_decoder_block,
)
from src.semester_1.module_01_transformers.week_1_attention.gqa import (
    grouped_query_attention,
    multi_query_attention,
)
from src.semester_1.module_01_transformers.week_1_attention.kv_cache import (
    cached_attention_step,
)
from src.semester_1.module_01_transformers.week_1_attention.positional import (
    sinusoidal_positional_encoding,
)
from src.semester_1.module_01_transformers.week_1_attention.rope import (
    apply_rope,
    compute_rope_frequencies,
)
from src.semester_1.module_01_transformers.week_1_attention.transformer import (
    decoder_block,
    transformer_decoder,
)
from src.semester_1.module_01_transformers.week_1_attention.visualization import (
    plot_attention_weights,
    plot_multi_head_attention,
    plot_positional_encoding,
    plot_positional_similarity,
    plot_scaling_effect,
)

__all__ = [
    "apply_rope",
    "cached_attention_step",
    "compute_rope_frequencies",
    "cross_attention",
    "decoder_block",
    "encoder_decoder_block",
    "grouped_query_attention",
    "multi_head_attention",
    "multi_query_attention",
    "plot_attention_weights",
    "plot_multi_head_attention",
    "plot_positional_encoding",
    "plot_positional_similarity",
    "plot_scaling_effect",
    "scaled_dot_product_attention",
    "sinusoidal_positional_encoding",
    "transformer_decoder",
]
