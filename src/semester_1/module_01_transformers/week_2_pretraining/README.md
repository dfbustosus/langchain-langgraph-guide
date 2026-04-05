# Week 2: Pre-training, Alignment & the LLM Training Pipeline

This week implements the mathematical foundations of the three-stage LLM
training pipeline and modern alignment methods — all from scratch in NumPy.

## Theory

### 1. Cross-Entropy Loss (Next-Token Prediction)

The pre-training objective. For each position the model emits logits over
the vocabulary and we measure how well those logits predict the actual
next token:

$$
\mathcal{L} = -\frac{1}{N}\sum_{i=1}^{N}
    \log\frac{e^{z_{i,t_i}}}{\sum_j e^{z_{i,j}}}
$$

where $z_{i,j}$ is the logit at position $i$ for token $j$ and $t_i$ is the
true token.

Implementation detail: the log-sum-exp trick subtracts $\max_j z_{i,j}$
before exponentiation to prevent overflow. This is what makes
`cross_entropy_loss` in `pretraining.py` numerically stable.

### 2. Perplexity

$$
\mathrm{PPL} = e^{\mathcal{L}}
$$

A perplexity of $V$ means the model is as uncertain as choosing uniformly
among $V$ candidates. Lower is better. A well-trained language model on
English text has PPL in the low single digits.

### 3. Learning-Rate Schedule

Modern LLM training uses warmup followed by cosine decay:

$$
\mathrm{lr}(t) =
\begin{cases}
\mathrm{max\_lr} \cdot \frac{t}{T_w} & t < T_w \\[6pt]
\mathrm{min\_lr} + \frac{1}{2}(\mathrm{max\_lr} - \mathrm{min\_lr})
\bigl(1 + \cos\bigl(\pi \cdot \frac{t - T_w}{T - T_w}\bigr)\bigr)
& t \ge T_w
\end{cases}
$$

Warmup prevents early instability when gradient norms are large. Cosine
decay empirically outperforms linear or step-wise schedules.

### 4. Training Compute Estimation

Kaplan et al. (2020) approximation:

$$
C \approx 6ND
$$

where $N$ is parameter count, $D$ is token count, and the factor 6
covers forward (2) + backward (4) passes.

GPU-hours follow from:

$$
\text{hours} = \frac{C}{\text{TFLOPS} \times \text{MFU} \times 10^{12} \times 3600}
$$

### 5. Chinchilla Scaling (Hoffmann et al., 2022)

Compute-optimal training balances model size and data:

$$
D^* \approx 20 \cdot N^*, \quad N^* = \sqrt{\frac{C}{120}}
$$

Models trained with fewer tokens than the Chinchilla ratio (e.g. GPT-3:
1.7 tokens/param) are *under-trained*. Models like LLaMA-3 (215
tokens/param) trade extra compute for a smaller, cheaper-to-serve model.

### 6. Supervised Fine-Tuning (SFT)

SFT converts a generic next-token predictor into an instruction-following
assistant by applying the language-model loss only on the assistant-response
span, not on the prompt tokens:

$$
\mathcal{L}_{\mathrm{SFT}} = -\frac{1}{R}\sum_{t=P}^{P+R-1}
\log p_\theta(x_{t+1}\mid x_{\le t})
$$

where the sequence is the concatenation of prompt tokens $p_1,\dots,p_P$
and response tokens $r_1,\dots,r_R$. This masking is what lets the model
learn to follow instructions rather than merely imitate the full transcript.

### 7. Bradley-Terry Preference Model

The foundation of reward modelling. Given a human preference
$y_w \succ y_l$:

$$
P(y_w \succ y_l) = \sigma\bigl(r(y_w) - r(y_l)\bigr)
$$

Training loss:

$$
\mathcal{L}_{RM} = -\mathbb{E}\bigl[\log\sigma\bigl(r(y_w) - r(y_l)\bigr)\bigr]
$$

This is a maximum-likelihood fit of a logistic model to pairwise
preferences. The gradient pushes the reward gap $r(y_w) - r(y_l)$
positive.

### 8. Reward Hacking

When the policy over-optimizes a learned proxy reward, it can exploit
reward-model errors. Mathematically, if the proxy $\hat{r}$ differs
from the true objective $r^*$, then:

$$
\arg\max_\pi \hat{r}(\pi) \neq \arg\max_\pi r^*(\pi)
$$

In practice, proxy reward keeps increasing while true quality degrades -
the classic Goodhart's Law failure mode.

### 9. RLHF Objective

The RLHF objective adds a KL penalty to prevent reward hacking:

$$
\max_\pi\;\mathbb{E}_{y \sim \pi}\bigl[
    r(y) - \beta\,\mathrm{KL}(\pi \,\|\, \pi_{\mathrm{ref}})
\bigr]
$$

where:

- $r(y)$ is the learned reward
- $\beta$ is the KL penalty coefficient
- $\pi_{\mathrm{ref}}$ is the supervised fine-tuned model

Higher $\beta$ keeps the policy closer to the reference but limits
reward improvement. Lower $\beta$ risks reward hacking.

### 10. PPO Clipped Surrogate

The optimization is done with PPO's clipped objective:

$$
L^{\mathrm{CLIP}} = \mathbb{E}\bigl[
    \min\bigl(r_t(\theta)\,A_t,\;
    \mathrm{clip}(r_t(\theta), 1{-}\varepsilon, 1{+}\varepsilon)\,A_t\bigr)
\bigr]
$$

where $r_t(\theta) = \pi_\theta(a_t|s_t) / \pi_{\mathrm{old}}(a_t|s_t)$.
Clipping prevents destructively large policy updates.

### 11. DPO (Rafailov et al., 2023)

DPO eliminates the explicit reward model. The key insight: the optimal
policy under the KL-constrained RLHF objective satisfies:

$$
r(y) = \beta\log\frac{\pi^*(y)}{\pi_{\mathrm{ref}}(y)} + \beta\log Z
$$

Substituting into the Bradley-Terry loss gives:

$$
\mathcal{L}_{\mathrm{DPO}} = -\mathbb{E}\Bigl[
    \log\sigma\Bigl(
        \beta\Bigl(
            \log\frac{\pi_\theta(y_w)}{\pi_{\mathrm{ref}}(y_w)}
          - \log\frac{\pi_\theta(y_l)}{\pi_{\mathrm{ref}}(y_l)}
        \Bigr)
    \Bigr)
\Bigr]
$$

The gradient weight $\sigma(-\beta\delta)$ is high when the model gets
the preference wrong, providing an automatic curriculum.

### 12. Constitutional AI (Bai et al., 2022)

Constitutional AI replaces human labelers with principles:

1. **Critique-Revision**: given a response and principle, generate a
   critique then a revised response.
2. **RLAIF**: use AI-generated preferences to train a reward model.

The multi-principle loop converges toward responses satisfying all
principles simultaneously, unlike single-objective RLHF which can
sacrifice one principle for another.

## Code-To-Theory Map

| File | Main Theory | What To Look For |
|------|-------------|------------------|
| `pretraining.py` | cross-entropy, perplexity, LR schedule, Chinchilla | log-sum-exp trick, cosine decay, 6ND formula |
| `sft.py` | masked response-only supervision | batch preparation, response mask, SFT loss |
| `reward_model.py` | Bradley-Terry model, reward training | sigmoid, gradient derivation, reward hacking demo |
| `rlhf.py` | RLHF objective, KL divergence, PPO | KL estimator, clipped surrogate, beta sweep |
| `dpo.py` | DPO loss, implicit reward, gradient | softplus form, gradient coefficient, RLHF equivalence |
| `constitutional.py` | Constitutional AI, RLAIF | critique-revision loop, multi-principle alignment |
| `visualization.py` | plotting utilities | training curves, DPO landscape, alignment comparison |

## Scope

Week 2 covers:

- Cross-entropy loss and perplexity for next-token prediction
- Learning-rate schedules (warmup + cosine decay)
- Training compute estimation (FLOPs, GPU-hours)
- Chinchilla-optimal scaling
- Supervised Fine-Tuning with response-only loss masking
- Known-model compute comparison (GPT-3 through LLaMA-3)
- Bradley-Terry preference model and reward-model training
- Reward hacking demonstration
- KL divergence (categorical and per-token estimator)
- PPO clipped surrogate objective
- RLHF objective with KL penalty
- Beta sweep showing reward-KL trade-off
- DPO loss, implicit reward, gradient analysis
- DPO-RLHF mathematical equivalence verification
- Constitutional AI critique-revision loop
- RLAIF preference generation
- Alignment method comparison (unaligned vs RLHF vs Constitutional AI)

## Code Layout

- `pretraining.py`: cross-entropy, perplexity, LR schedule, compute estimation, Chinchilla
- `sft.py`: instruction-response batch preparation, masked SFT loss, synthetic training
- `reward_model.py`: sigmoid, Bradley-Terry, reward training, reward hacking
- `rlhf.py`: KL divergence, PPO, RLHF objective, beta sweep
- `dpo.py`: DPO loss, implicit reward, gradient coefficient, simulation
- `constitutional.py`: principles, critique-revision, RLAIF, method comparison
- `visualization.py`: 7 plotting functions for lecture and lab use
- `demo.py`: full Week 2 lecture runner (12 sections)

## Environment Setup

From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

## What To Run

### 1. Run the full Week 2 demonstration

```bash
source .venv/bin/activate
python -m src.semester_1.module_01_transformers.week_2_pretraining.demo
```

Expected outcome:

- Exits with code 0
- Prints 13 sections in order
- Final block is `DEMONSTRATION COMPLETE`

Expected section headers:

```text
1. CROSS-ENTROPY LOSS & PERPLEXITY
2. LEARNING-RATE SCHEDULE (WARMUP + COSINE DECAY)
3. COMPUTE ESTIMATION & CHINCHILLA SCALING
4. SUPERVISED FINE-TUNING (SFT)
5. REWARD MODEL & BRADLEY-TERRY
6. REWARD HACKING
7. RLHF: KL DIVERGENCE & PPO
8. KL PENALTY TRADE-OFF (beta SWEEP)
8. DIRECT PREFERENCE OPTIMIZATION (DPO)
9. CONSTITUTIONAL AI
10. RLAIF: AI-GENERATED PREFERENCES
11. ALIGNMENT METHOD COMPARISON
12. VISUALIZATION ARTIFACTS
```

### 2. Generate and save visualization artifacts

```bash
source .venv/bin/activate
python -m src.semester_1.module_01_transformers.week_2_pretraining.demo \
    --save-dir outputs/week_2_visualizations
```

Expected output directory:

```text
training_curves.png
lr_schedule.png
reward_distribution.png
dpo_loss_landscape.png
alignment_comparison.png
reward_hacking.png
kl_penalty_tradeoff.png
```

### 3. Run the Week 2 test suite

```bash
source .venv/bin/activate
python -m pytest tests/unit/semester_1/module_01/ -q
```

Expected:

```text
226 passed
```

### 4. Run lint checks

```bash
source .venv/bin/activate
ruff check src/semester_1/module_01_transformers/week_2_pretraining/ \
    tests/unit/semester_1/module_01/
```

Expected:

```text
All checks passed!
```

## Fast Verification

```bash
source .venv/bin/activate
python -m src.semester_1.module_01_transformers.week_2_pretraining.demo \
    --save-dir outputs/week_2_visualizations | tail -20
```

```bash
source .venv/bin/activate
python -m pytest tests/unit/semester_1/module_01/ -q && \
ruff check src/semester_1/module_01_transformers/week_2_pretraining/ \
    tests/unit/semester_1/module_01/
```

## Required Reading

- Ouyang et al., "Training language models to follow instructions with
  human feedback" (2022) - NeurIPS
- Rafailov et al., "Direct Preference Optimization" (2023) - NeurIPS
- Bai et al., "Constitutional AI: Harmlessness from AI Feedback" (2022)
- Hoffmann et al., "Training Compute-Optimal Large Language Models" (2022)
- Kaplan et al., "Scaling Laws for Neural Language Models" (2020)

## Current Verification Baseline

- Demo runs successfully (12 sections + 7 visualization artifacts)
- Tests: 226 passed (133 Week 1 + 93 Week 2)
- Ruff: All checks passed
