# Week 3: Scaling Laws, Tokenization & Inference

## Overview

This module implements the mathematics of neural scaling laws, sub-word
tokenization, autoregressive decoding strategies, Mixture-of-Experts routing,
speculative decoding, and inference-serving economics — all from scratch in NumPy.

## Topics Covered

### Monday — Scaling Laws & Emergent Abilities
- **Power-law scaling**: $L(N) = a \cdot N^{-\alpha}$ — the universal functional form
- **Kaplan scaling law**: bivariate loss prediction $L(N, D)$
- **Chinchilla scaling**: compute-optimal model/data allocation
- **Emergent abilities**: sigmoid phase transitions at scale
- **Power-law fitting**: OLS in log-log space

### Tuesday — Paper: Kaplan et al. (2020)
- Power-law relationships between loss and model size / data / compute
- Optimal allocation of a fixed compute budget
- Comparison with Hoffmann et al. "Chinchilla" (2022)

### Wednesday — Tokenization & Inference Mechanics
- **BPE from scratch**: pair counting, greedy merge algorithm, encode/decode
- **Tokenizer family comparison**: byte-level BPE, SentencePiece-style, WordPiece-style
- **Vocabulary analysis**: compression ratio, sub-word length distribution
- **Decoding strategies**: greedy, temperature sampling, top-k, nucleus (top-p)
- **Beam search**: maintain B partial hypotheses by cumulative log-probability
- **Speculative decoding**: draft + verify with exact output distribution guarantee
- **Mixture of Experts**: top-k routing, expert FFN, load-balancing auxiliary loss
- **Inference profiling**: TTFT, tokens/sec, provider cost, and continuous batching

### Thursday–Friday — Lab
- Run the demo (`python -m src.semester_1.module_01_transformers.week_3_inference.demo`)
- Explore scaling law predictions across model sizes
- Train a BPE tokenizer, analyze vocabulary statistics
- Compare tokenizer families on the same text and inspect token-count deltas
- Compare decoding strategies on synthetic logit sequences
- Benchmark local decoding latency and estimate provider TTFT / tokens-per-second
- Simulate continuous batching to study throughput-vs-latency trade-offs
- Profile MoE expert utilization and routing balance
- Visualise speculative decoding speedup curves

## Module Structure

| File | Description |
|------|-------------|
| `scaling.py` | Kaplan & Chinchilla scaling laws, compute-optimal allocation, emergent abilities, power-law fitting |
| `tokenization.py` | BPE tokenizer (train / encode / decode), vocabulary analysis, tokenizer-family comparison |
| `decoding.py` | Greedy, temperature, top-k, nucleus sampling, beam search |
| `moe.py` | MoE layer: top-k gating, expert FFN, auxiliary load-balancing loss |
| `profiling.py` | Decoding latency measurement, TTFT/tokens-per-second estimation, continuous batching |
| `speculative.py` | Speculative decoding: draft verification, acceptance rate, speedup estimation |
| `visualization.py` | Seven plotting functions for lecture and lab use |
| `demo.py` | 13-section interactive demonstration |

## Key Mathematical Results

### Chinchilla Optimal Allocation

$$L(N, D) = E + \frac{A}{N^\alpha} + \frac{B}{D^\beta}$$

Given compute budget $C \approx 6ND$:

$$N^* = G \cdot C^{\beta/(\alpha+\beta)}, \quad D^* = \frac{C}{6N^*}$$

### Speculative Decoding Guarantee

Token $i$ accepted with probability $\min\!\bigl(1,\; p(x_i)/q(x_i)\bigr)$.
On rejection, resample from $\max(0, p - q) / Z$.
**Result**: output distribution is exactly $p$, regardless of draft quality.

### MoE Auxiliary Loss

$$\mathcal{L}_{\text{aux}} = N \sum_{i=1}^{N} f_i \cdot p_i$$

Minimised when routing is perfectly uniform ($f_i = p_i = 1/N$).

## Running

```bash
# Tests
pytest tests/unit/semester_1/module_01/test_scaling.py \
       tests/unit/semester_1/module_01/test_tokenization.py \
    tests/unit/semester_1/module_01/test_profiling.py \
       tests/unit/semester_1/module_01/test_decoding.py \
       tests/unit/semester_1/module_01/test_moe.py \
       tests/unit/semester_1/module_01/test_speculative.py \
       tests/unit/semester_1/module_01/test_week3_visualization.py -v

# Demo with saved visualizations
python -m src.semester_1.module_01_transformers.week_3_inference.demo \
    --save-dir outputs/week_3_visualizations
```

## References

- Kaplan et al., "Scaling Laws for Neural Language Models" (2020)
- Hoffmann et al., "Training Compute-Optimal Large Language Models" (2022)
- Wei et al., "Emergent Abilities of Large Language Models" (2022)
- Sennrich et al., "Neural Machine Translation of Rare Words with Subword Units" (2016)
- Kudo and Richardson, "SentencePiece" (2018)
- Wu et al., "Google's Neural Machine Translation System" (2016)
- Holtzman et al., "The Curious Case of Neural Text Degeneration" (ICLR 2020)
- Fedus et al., "Switch Transformers" (JMLR 2022)
- Leviathan et al., "Fast Inference from Transformers via Speculative Decoding" (ICML 2023)
