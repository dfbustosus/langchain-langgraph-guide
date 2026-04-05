# Week 4: The Modern LLM Landscape & Provider APIs

## Overview

This module implements a provider-agnostic LLM client from scratch, with a
focus on the real engineering concerns that appear once a team moves beyond a
single-model prototype: provider abstraction, request/response normalization,
streaming, retry policies, token estimation, and cost control.

## Topics Covered

### Monday — LLM Provider Landscape 2025-2026
- Closed-source providers: OpenAI, Anthropic, Google
- Open-source families: Llama, Mistral, DeepSeek, Qwen
- Reasoning models and test-time compute scaling
- Model selection criteria: capability, latency, cost, compliance, context
- Multi-model routing strategies for production systems

### Wednesday — API Design Patterns & Provider Abstraction
- OpenAI Chat Completions wire format
- Anthropic Messages API wire format
- Google Generative Language API / Gemini request-response format
- Cross-provider differences in tool calling, streaming, and system prompts
- Trade-offs between direct API use and abstraction layers

### Thursday–Friday — Lab
- Build a provider-agnostic client without frameworks
- Implement OpenAI, Anthropic, Google, and Ollama providers
- Add streaming support through SSE parsing and delta assembly
- Add retry with exponential backoff and jitter
- Track token usage and per-request cost

## Module Structure

| File | Description |
|------|-------------|
| `models.py` | Model registry, pricing, capabilities, and workload comparison |
| `messages.py` | Type-safe conversation protocol and provider serialisation helpers |
| `client.py` | Abstract provider client plus OpenAI, Anthropic, Google, and Ollama backends |
| `retry.py` | Backoff and jitter strategies with analytical and Monte Carlo comparison |
| `tokens.py` | Token estimation heuristics, request costing, and monthly projections |
| `streaming.py` | SSE parsing and stream-delta assembly |
| `visualization.py` | Cost, context-window, capability, and retry comparison plots |
| `demo.py` | End-to-end interactive demonstration using fake transport |

## Running

```bash
pytest tests/unit/semester_1/module_01/test_models.py \
       tests/unit/semester_1/module_01/test_messages.py \
       tests/unit/semester_1/module_01/test_client.py \
       tests/unit/semester_1/module_01/test_retry.py \
       tests/unit/semester_1/module_01/test_tokens.py \
       tests/unit/semester_1/module_01/test_streaming.py \
       tests/unit/semester_1/module_01/test_week4_visualization.py -v

python -m src.semester_1.module_01_transformers.week_4_apis.demo

python -m src.semester_1.module_01_transformers.week_4_apis.demo \
    --save-dir outputs/week_4_visualizations
```

## References

- Brown et al., "Language Models are Few-Shot Learners" (2020)
- OpenAI API documentation (2025)
- Anthropic Messages API documentation (2025)
- Google Generative Language API documentation (2025)