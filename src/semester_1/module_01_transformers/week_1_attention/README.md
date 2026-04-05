# Week 1: Attention Mechanisms & the Transformer

This week implements the mathematical core of Transformer models and the
modern production variants that matter in real systems.

## Theory

This week is not just an implementation exercise. Each file encodes a specific
piece of Transformer theory. The intent is that a student can move from the
mathematics to the NumPy implementation without any conceptual gaps.

### 1. Scaled Dot-Product Attention

Defined as:

$$
\mathrm{Attention}(Q, K, V) = \mathrm{softmax}\left(\frac{QK^\top}{\sqrt{d_k}}\right)V
$$

Interpretation:

- Each query vector scores every key by dot product.
- The softmax converts those scores into a probability distribution.
- The output is the weighted average of the value vectors.

Why the scaling term matters:

- If query and key coordinates are approximately unit variance, then the raw
    dot-product variance grows like $d_k$.
- Large logits saturate softmax.
- Saturated softmax produces near-one-hot attention and poor gradients.
- Dividing by $\sqrt{d_k}$ normalizes the score scale back to $O(1)$.

This theory is implemented in `attention.py` by:

- stable softmax
- additive masking
- scaled dot-product score computation
- weighted aggregation over values

### 2. Multi-Head Attention

Instead of one attention operation in the full model space, we project into
multiple lower-dimensional subspaces:

$$
\mathrm{head}_i = \mathrm{Attention}(QW_i^Q, KW_i^K, VW_i^V)
$$

$$
\mathrm{MultiHead}(Q, K, V) = \mathrm{Concat}(\mathrm{head}_1, \dots, \mathrm{head}_h)W^O
$$

Why this exists:

- A single attention map is too restrictive.
- Different heads can specialize in different relationships.
- In practice, heads learn local, long-range, structural, or delimiter-focused
    patterns.

In the code, this appears as:

- linear projections into head space
- reshape/transposition into `(batch, heads, seq, d_k)`
- independent per-head attention
- concatenation plus output projection

### 3. Causal Masking

For autoregressive generation, token $i$ must not attend to future tokens
$j > i$.

The mask is an additive matrix with:

- `0` where attention is allowed
- `-inf` where attention is forbidden

After adding the mask before softmax, forbidden positions receive probability
zero.

This is what makes decoder-only language modeling valid: the model predicts the
next token using only the prefix.

### 4. Sinusoidal Positional Encoding

Because pure attention is permutation-invariant, token order must be injected.
The original Transformer uses deterministic sinusoidal encodings:

$$
PE(pos, 2i) = \sin\left(\frac{pos}{10000^{2i / d_{model}}}\right)
$$

$$
PE(pos, 2i+1) = \cos\left(\frac{pos}{10000^{2i / d_{model}}}\right)
$$

Why this matters:

- Different dimensions operate at different frequencies.
- Nearby positions remain distinguishable.
- Long-range position is still represented.
- Relative offsets are approximately recoverable through linear operations.

This theory is implemented in `positional.py`, and the similarity structure is
visualized in `visualization.py`.

### 5. Decoder Block Theory

The minimal decoder stack used here follows the modern Pre-LN pattern:

$$
x_1 = x + \mathrm{MaskedSelfAttention}(\mathrm{LayerNorm}(x))
$$

$$
x_2 = x_1 + \mathrm{FFN}(\mathrm{LayerNorm}(x_1))
$$

Why these pieces exist:

- Residual connections preserve signal flow across depth.
- Layer normalization stabilizes feature scale.
- The feed-forward network performs per-token nonlinear transformation.
- Masked self-attention mixes information across earlier positions.

The feed-forward network is position-wise:

$$
\mathrm{FFN}(x) = \max(0, xW_1 + b_1)W_2 + b_2
$$

This is implemented in `transformer.py`.

### 6. Cross-Attention and Encoder-Decoder Models

Cross-attention changes the source of the tensors:

- $Q$ comes from the decoder hidden state
- $K$ and $V$ come from the encoder output

So the mechanism becomes:

$$
\mathrm{CrossAttention}(Q_{dec}, K_{enc}, V_{enc}) =
\mathrm{softmax}\left(\frac{Q_{dec}K_{enc}^\top}{\sqrt{d_k}}\right)V_{enc}
$$

This is what allows sequence-to-sequence models such as T5, BART, and Whisper
to condition generation on a separate input sequence.

This is implemented in `cross_attention.py`.

### 7. Rotary Position Embeddings (RoPE)

Modern LLMs typically do not add positional vectors to token embeddings.
Instead, they rotate query and key pairs in 2D subspaces.

For each coordinate pair, position induces a rotation:

$$
R(\theta) =
\begin{bmatrix}
\cos \theta & -\sin \theta \\
\sin \theta & \cos \theta
\end{bmatrix}
$$

The critical property is:

$$
\langle \mathrm{RoPE}(q, m), \mathrm{RoPE}(k, n) \rangle
= q^\top R(n-m)k
$$

So the interaction depends on relative offset $n-m$, not just absolute index.

Why RoPE matters in production:

- better relative position behavior than additive encodings
- natural extrapolation to longer contexts
- parameter-free
- used by LLaMA, Mistral, Qwen, DeepSeek, Phi, and other modern open models

This is implemented and explicitly verified in `rope.py`.

### 8. KV-Cache Theory

During autoregressive inference, recomputing keys and values for the full prefix
at every step is wasteful.

Without a cache:

- step $t$ recomputes all projected keys and values for tokens $1..t$
- total generation cost accumulates redundant work

With a cache:

- previously computed keys and values are stored
- only the new token's projections are computed
- the current query attends over cached keys and values

This does not change the result. It is an exact systems optimization.

Why it matters:

- generation latency depends heavily on KV reuse
- KV memory becomes a first-order deployment constraint for long contexts
- this is why cache compression, paged attention, GQA, and MQA matter

This is implemented in `kv_cache.py`.

### 9. GQA and MQA Theory

Standard multi-head attention allocates one key head and one value head per
query head. That makes the KV-cache large.

Grouped Query Attention reduces the number of KV heads:

- query heads: $h$
- KV groups: $g$
- each KV group is shared across $h/g$ query heads

Multi-Query Attention is the limiting case $g = 1$.

Why this matters:

- cache memory drops by a factor of roughly $h/g$
- most of the representational benefit of multiple query heads remains
- this is a practical deployment optimization used in modern frontier models

This is implemented in `gqa.py`.

### 10. Complexity and Profiling

The central computational fact of standard self-attention is:

$$
O(n^2 d)
$$

where:

- $n$ is sequence length
- $d$ is hidden dimension

Why this matters:

- doubling context roughly quadruples the pairwise attention work
- memory also grows with the attention matrix
- long-context inference is constrained by both FLOPs and cache size

These ideas are made concrete in `profiling.py` and visualized in
`visualization.py`.

## Code-To-Theory Map

| File | Main Theory | What To Look For |
|------|-------------|------------------|
| `attention.py` | scaled attention, masking, multi-head decomposition | score scaling, head reshaping, softmax stability |
| `positional.py` | sinusoidal positional encoding | frequency ladder, relative similarity structure |
| `transformer.py` | Pre-LN decoder block | residual path, FFN, layer norm, causal stack |
| `cross_attention.py` | encoder-decoder conditioning | separate decoder queries and encoder keys/values |
| `rope.py` | relative position through rotation | frequency construction, pairwise rotation, invariance check |
| `kv_cache.py` | exact inference optimization | append-only cached K/V, cached vs uncached equivalence |
| `gqa.py` | KV-sharing architectures | fewer KV groups than query heads |
| `profiling.py` | compute and memory scaling | FLOPs formulas, latency growth, cache cost |
| `visualization.py` | interpretability and structural diagnostics | heatmaps, similarity plots, scaling plots |

## Scope

Week 1 covers:

- Scaled dot-product attention
- Multi-head attention
- Causal masking
- Sinusoidal positional encoding
- Minimal decoder-only Transformer block
- Cross-attention for encoder-decoder models
- Rotary Position Embeddings (RoPE)
- KV-cache for efficient autoregressive inference
- Grouped Query Attention (GQA) and Multi-Query Attention (MQA)
- Profiling and complexity analysis

## Code Layout

- `attention.py`: softmax, causal mask, scaled dot-product attention, multi-head attention
- `positional.py`: sinusoidal positional encoding and relative position analysis
- `transformer.py`: layer norm, feed-forward network, decoder block, decoder stack
- `cross_attention.py`: encoder block, cross-attention, encoder-decoder block
- `rope.py`: rotary position embeddings and translation-invariance verification
- `kv_cache.py`: KV-cache data structures, cached attention, memory estimation
- `gqa.py`: GQA/MQA implementations and variant comparisons
- `profiling.py`: FLOPs, memory, empirical scaling utilities
- `visualization.py`: plotting utilities for lecture and lab use
- `demo.py`: full Week 1 lecture runner

## Environment Setup

From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

Expected outcome:

- Package installs successfully in editable mode
- `numpy`, `matplotlib`, `pytest`, `ruff`, and `mypy` are available in `.venv`

## What To Run

### 1. Run the full Week 1 demonstration

```bash
source .venv/bin/activate
python -m src.semester_1.module_01_transformers.week_1_attention.demo
```

Expected outcome:

- The script exits with code `0`
- It prints 13 sections in order
- The final block is `DEMONSTRATION COMPLETE`

Expected section headers:

```text
1. SCALED DOT-PRODUCT ATTENTION
2. WHY SCALING BY 1/sqrt(d_k) MATTERS
3. CAUSAL MASKING
4. MULTI-HEAD ATTENTION
5. SINUSOIDAL POSITIONAL ENCODING
6. FULL TRANSFORMER DECODER
7. PARAMETER COUNTING
8. SCALING ANALYSIS: O(n^2) EMPIRICALLY
9. CROSS-ATTENTION (ENCODER-DECODER)
10. ROTARY POSITION EMBEDDINGS (RoPE)
11. KV-CACHE: EFFICIENT AUTOREGRESSIVE INFERENCE
12. GROUPED QUERY ATTENTION (GQA) & MULTI-QUERY ATTENTION (MQA)
13. VISUALIZATION ARTIFACTS
```

Expected numeric sanity checks in the output:

- Attention weights rows sum to `1.000000`
- `GQA(g=h) vs MHA max diff: 0.00e+00`
- KV-cache correctness reports very small diffs, on the order of `1e-10` to `1e-9`
- The visualization section reports five generated figure artifacts
- The demo ends with the Week 1 key takeaways

### 2. Generate and save visualization artifacts

```bash
source .venv/bin/activate
python -m src.semester_1.module_01_transformers.week_1_attention.demo \
    --save-dir outputs/week_1_visualizations
```

Expected outcome:

- The script exits with code `0`
- The output reports that five visualization artifacts were saved
- The target directory contains:

```text
attention_weights.png
multi_head_attention.png
positional_encoding.png
positional_similarity.png
scaling_effect.png
```

### 3. Run the Week 1 test suite

```bash
source .venv/bin/activate
python -m pytest tests/unit/semester_1/module_01/
```

Expected outcome:

- All tests pass
- Current expected result:

```text
133 passed
```

### 4. Run lint checks

```bash
source .venv/bin/activate
ruff check src/semester_1/module_01_transformers/week_1_attention/ tests/unit/semester_1/module_01/
```

Expected outcome:

```text
All checks passed!
```

## Fast Verification Commands

Use these when you want a quick smoke test instead of reading the full demo output.

### Confirm the demo reached the end

```bash
source .venv/bin/activate
python -m src.semester_1.module_01_transformers.week_1_attention.demo | tail -20
```

Expected outcome:

- Output includes `DEMONSTRATION COMPLETE`
- Output includes the visualization section
- Output includes the final key takeaways

### Confirm saved figures exist

```bash
source .venv/bin/activate
python -m src.semester_1.module_01_transformers.week_1_attention.demo \
    --save-dir outputs/week_1_visualizations >/dev/null && \
ls outputs/week_1_visualizations
```

Expected outcome:

- The directory lists the five PNG files documented above

### Confirm tests and lint in one shot

```bash
source .venv/bin/activate
python -m pytest tests/unit/semester_1/module_01/ && \
ruff check src/semester_1/module_01_transformers/week_1_attention/ tests/unit/semester_1/module_01/
```

Expected outcome:

- Tests pass
- Ruff reports no findings

## What "Working" Means For Week 1

Week 1 is considered complete when all of the following are true:

1. The demo script runs from start to finish without exceptions.
2. The unit test suite passes completely.
3. Ruff reports zero lint violations.
4. The package imports work from the repository root.
5. The visualization layer can generate and save all five figure artifacts.

## Example Imports

```python
from src.semester_1.module_01_transformers.week_1_attention import (
    apply_rope,
    compute_rope_frequencies,
    cross_attention,
    grouped_query_attention,
    multi_head_attention,
    transformer_decoder,
)
```

## Current Verification Baseline

Latest verified state:

- Demo runs successfully
- Demo saves five visualization artifacts when `--save-dir` is provided
- Week 1 tests: `133 passed`
- Ruff: `All checks passed!`

If these numbers change after further development, update this file so the
runbook remains truthful.