"""Week 3: Scaling Laws, Tokenization & Inference.

This module implements the mathematics of scaling laws, Byte Pair Encoding
tokenization, autoregressive decoding strategies, Mixture-of-Experts
routing, and speculative decoding — all from scratch in NumPy.

Modules:
    scaling: Kaplan/Chinchilla scaling laws, emergent abilities, power-law fitting
    tokenization: BPE tokenizer from scratch, vocabulary analysis, tokenizer comparison
    decoding: Greedy, beam search, temperature, top-k, nucleus (top-p) sampling
    moe: Mixture-of-Experts routing, load balancing, expert selection
    profiling: inference latency, cost, and continuous batching simulation
    speculative: Speculative decoding with draft model and verification
    visualization: Plotting utilities for lecture and lab use
"""

from src.semester_1.module_01_transformers.week_3_inference.decoding import (
    beam_search,
    greedy_decode,
    sample_with_temperature,
    top_k_sample,
    top_p_sample,
)
from src.semester_1.module_01_transformers.week_3_inference.moe import (
    MoEConfig,
    MoEOutput,
    auxiliary_load_balancing_loss,
    init_moe_params,
    moe_forward,
    top_k_gating,
)
from src.semester_1.module_01_transformers.week_3_inference.profiling import (
    CompletedRequest,
    ContinuousBatchingMetrics,
    DecodingLatencyBenchmark,
    InferenceRequest,
    ProviderInferenceBenchmark,
    benchmark_decoding_latency,
    benchmark_provider_inference,
    estimate_decode_tokens_per_second,
    estimate_ttft_ms,
    simulate_continuous_batching,
)
from src.semester_1.module_01_transformers.week_3_inference.scaling import (
    chinchilla_scaling_law,
    emergent_ability_curve,
    fit_scaling_law,
    kaplan_scaling_law,
    power_law,
)
from src.semester_1.module_01_transformers.week_3_inference.speculative import (
    acceptance_rate,
    speculative_decode,
    verify_draft_tokens,
)
from src.semester_1.module_01_transformers.week_3_inference.tokenization import (
    BPETokenizer,
    TokenizerComparison,
    TokenizerFamily,
    byte_bpe_like_tokens,
    byte_pair_counts,
    compare_tokenizer_families,
    merge_pair,
    sentencepiece_like_tokens,
    wordpiece_like_tokens,
)

__all__ = [
    "BPETokenizer",
    "CompletedRequest",
    "ContinuousBatchingMetrics",
    "DecodingLatencyBenchmark",
    "InferenceRequest",
    "MoEConfig",
    "MoEOutput",
    "ProviderInferenceBenchmark",
    "TokenizerComparison",
    "TokenizerFamily",
    "acceptance_rate",
    "auxiliary_load_balancing_loss",
    "beam_search",
    "benchmark_decoding_latency",
    "benchmark_provider_inference",
    "byte_bpe_like_tokens",
    "byte_pair_counts",
    "chinchilla_scaling_law",
    "compare_tokenizer_families",
    "emergent_ability_curve",
    "estimate_decode_tokens_per_second",
    "estimate_ttft_ms",
    "fit_scaling_law",
    "greedy_decode",
    "init_moe_params",
    "kaplan_scaling_law",
    "merge_pair",
    "moe_forward",
    "power_law",
    "sample_with_temperature",
    "sentencepiece_like_tokens",
    "simulate_continuous_batching",
    "speculative_decode",
    "top_k_gating",
    "top_k_sample",
    "top_p_sample",
    "verify_draft_tokens",
    "wordpiece_like_tokens",
]
