"""Interactive demonstration of Week 4: LLM Landscape & Provider APIs.

Run with::

    python -m src.semester_1.module_01_transformers.week_4_apis.demo
    python -m src.semester_1.module_01_transformers.week_4_apis.demo \
        --save-dir outputs/week_4_visualizations

This demo exercises:
1. Model registry exploration and cost estimation
2. Message protocol and provider serialisation
3. Retry strategy analysis and comparison
4. Token estimation accuracy
5. SSE stream parsing and assembly
6. Provider client with fake transport (no real API calls)
7. Visualization artifacts for cost, context, retry, and capability analysis
"""

from __future__ import annotations

import argparse
import json
import os
import textwrap
from pathlib import Path
from typing import TYPE_CHECKING

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

if TYPE_CHECKING:
    from matplotlib.figure import Figure

from src.semester_1.module_01_transformers.week_4_apis.client import (
    FakeTransport,
    HTTPResponse,
    LLMRequest,
    OpenAIProvider,
)
from src.semester_1.module_01_transformers.week_4_apis.messages import (
    Conversation,
    assistant,
    system,
    user,
)
from src.semester_1.module_01_transformers.week_4_apis.models import (
    MODEL_REGISTRY,
    cheapest_capable_model,
    compare_models_for_workload,
    estimate_request_cost,
)
from src.semester_1.module_01_transformers.week_4_apis.retry import (
    JitterStrategy,
    compare_strategies,
    expected_total_wait,
)
from src.semester_1.module_01_transformers.week_4_apis.streaming import (
    StreamAssembler,
    parse_sse_stream,
)
from src.semester_1.module_01_transformers.week_4_apis.tokens import (
    CostTracker,
    estimate_tokens_by_chars,
    estimate_tokens_by_words,
    estimate_tokens_ensemble,
    project_monthly_cost,
)
from src.semester_1.module_01_transformers.week_4_apis.tokens import (
    compute_request_cost as compute_cost,
)
from src.semester_1.module_01_transformers.week_4_apis.visualization import (
    plot_capability_matrix,
    plot_context_windows,
    plot_cost_breakdown,
    plot_cost_comparison,
    plot_retry_distributions,
)


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for the demo runner."""
    parser = argparse.ArgumentParser(description="Week 4 Demo")
    parser.add_argument(
        "--save-dir",
        type=str,
        default=None,
        help="Directory to save visualization PNGs.",
    )
    return parser.parse_args()


def save_figure_if_requested(fig: Figure, name: str, save_dir: str | None) -> None:
    """Persist a matplotlib figure when a save directory is provided."""
    if save_dir is not None:
        Path(save_dir).mkdir(parents=True, exist_ok=True)
        path = os.path.join(save_dir, f"{name}.png")
        fig.savefig(path, dpi=150, bbox_inches="tight")
        print(f"    Saved: {path}")
    plt.close(fig)


def _banner(title: str) -> None:
    """Print a section banner."""
    width = 60
    print(f"\n{'=' * width}")
    print(f"  {title}")
    print(f"{'=' * width}\n")


# ---------------------------------------------------------------------------
# 1. Model Registry
# ---------------------------------------------------------------------------


def demo_model_registry() -> None:
    """Explore the model registry."""
    _banner("1. Model Registry & Cost Estimation")

    print(f"Registered models: {len(MODEL_REGISTRY)}\n")
    for _model_id, info in MODEL_REGISTRY.items():
        cost = estimate_request_cost(info, 1000, 500)
        print(
            f"  {info.display_name:<25s} "
            f"ctx={info.context_window:>10,} "
            f"${cost:>10.6f}/req "
            f"[{info.provider.name}]"
        )

    # Comparison
    gpt4o = MODEL_REGISTRY["gpt-4o"]
    claude = MODEL_REGISTRY["claude-sonnet-4-20250514"]
    cmp = compare_models_for_workload(gpt4o, claude, 2000, 1000)
    print("\n  GPT-4o vs Claude Sonnet 4 (2K in / 1K out):")
    print(f"    Cost ratio: {cmp.cost_ratio:.2f}x")
    print(f"    GPT-4o: ${cmp.cost_a:.6f}  Claude: ${cmp.cost_b:.6f}")

    # Cheapest capable
    best = cheapest_capable_model({"supports_tools", "supports_vision"}, 1000, 500)
    if best:
        print(f"\n  Cheapest model with tools+vision: {best.display_name}")


# ---------------------------------------------------------------------------
# 2. Message Protocol
# ---------------------------------------------------------------------------


def demo_messages() -> None:
    """Demonstrate message creation and serialisation."""
    _banner("2. Message Protocol & Serialisation")

    conv = Conversation()
    conv.add(system("You are a helpful assistant."))
    conv.add(user("What is the capital of France?"))
    conv.add(assistant("The capital of France is Paris."))
    conv.add(user("What about Germany?"))

    print(f"  Messages: {len(conv)}")
    print(f"  Estimated tokens: {conv.estimate_tokens()}\n")

    # OpenAI format
    openai_msgs = conv.to_openai_format()
    print("  OpenAI format (first message):")
    print(f"    {json.dumps(openai_msgs[0], indent=4)[:200]}...\n")

    # Anthropic format
    sys_prompt, anth_msgs = conv.to_anthropic_format()
    print(f"  Anthropic system prompt: {sys_prompt!r}")
    print(f"  Anthropic messages count: {len(anth_msgs)}\n")

    # Truncation
    truncated = conv.truncate_to_budget(30)
    print(f"  Truncated to 30 tokens: {len(truncated)} messages")


# ---------------------------------------------------------------------------
# 3. Retry Strategies
# ---------------------------------------------------------------------------


def demo_retry_strategies() -> None:
    """Analyse and compare retry strategies."""
    _banner("3. Retry Strategy Analysis")

    print("  Expected total wait (5 attempts, base=1s, cap=60s):\n")
    for strat in JitterStrategy:
        ewt = expected_total_wait(5, strat)
        print(f"    {strat.name:<15s}: {ewt:>8.2f}s")

    print("\n  Monte Carlo comparison (10,000 simulations):\n")
    results = compare_strategies(max_attempts=5, num_simulations=10_000)
    print(f"    {'Strategy':<15s} {'Mean':>8s} {'Std':>8s} {'P50':>8s} {'P95':>8s} {'P99':>8s}")
    print(f"    {'-' * 55}")
    for r in results:
        print(
            f"    {r.strategy:<15s} "
            f"{r.simulated_mean:>8.2f} "
            f"{r.simulated_std:>8.2f} "
            f"{r.simulated_p50:>8.2f} "
            f"{r.simulated_p95:>8.2f} "
            f"{r.simulated_p99:>8.2f}"
        )


# ---------------------------------------------------------------------------
# 4. Token Estimation
# ---------------------------------------------------------------------------


def demo_token_estimation() -> None:
    """Demonstrate token estimation methods."""
    _banner("4. Token Estimation & Cost Tracking")

    sample = (
        "The Transformer architecture uses scaled dot-product attention "
        "to compute relevance scores between all pairs of tokens in a "
        "sequence. Multi-head attention allows the model to attend to "
        "information from different representation subspaces."
    )

    char_est = estimate_tokens_by_chars(sample)
    word_est = estimate_tokens_by_words(sample)
    ensemble = estimate_tokens_ensemble(sample)
    print(f"  Sample: {sample[:60]}...")
    print(f"  Characters: {len(sample)}, Words: {len(sample.split())}")
    print(f"  Char estimate:     {char_est} tokens")
    print(f"  Word estimate:     {word_est} tokens")
    print(f"  Ensemble estimate: {ensemble} tokens\n")

    # Cost tracking
    tracker = CostTracker(budget=0.10)
    gpt4o = MODEL_REGISTRY["gpt-4o"]
    for _ in range(5):
        cost = compute_cost(
            500, 200, gpt4o.pricing.input_per_million, gpt4o.pricing.output_per_million
        )
        tracker.record(cost)

    print("  After 5 requests (GPT-4o, 500in/200out each):")
    print(f"    Total cost: ${tracker.total_cost:.6f}")
    print(f"    Budget remaining: ${tracker.budget_remaining:.6f}")
    print(f"    Avg per request: ${tracker.avg_cost_per_request:.6f}\n")

    # Monthly projection
    proj = project_monthly_cost(
        daily_requests=100,
        avg_input_tokens=1000,
        avg_output_tokens=500,
        input_price_per_million=gpt4o.pricing.input_per_million,
        output_price_per_million=gpt4o.pricing.output_per_million,
    )
    print("  Monthly projection (100 req/day, GPT-4o):")
    print(f"    Per request: ${proj.cost_per_request:.6f}")
    print(f"    Daily: ${proj.daily_cost:.4f}")
    print(f"    Monthly: ${proj.monthly_cost:.4f}")


# ---------------------------------------------------------------------------
# 5. SSE Streaming
# ---------------------------------------------------------------------------


def demo_streaming() -> None:
    """Demonstrate SSE parsing and stream assembly."""
    _banner("5. SSE Stream Parsing & Assembly")

    raw_sse = textwrap.dedent("""\
        data: {"choices":[{"delta":{"role":"assistant","content":""},"index":0}]}

        data: {"choices":[{"delta":{"content":"Hello"},"index":0}]}

        data: {"choices":[{"delta":{"content":" world"},"index":0}]}

        data: {"choices":[{"delta":{"content":"!"},"index":0,"finish_reason":"stop"}]}

        data: [DONE]

    """)

    events = parse_sse_stream(raw_sse)
    print(f"  Parsed {len(events)} SSE events\n")

    asm = StreamAssembler()
    for ev in events:
        if ev.data == "[DONE]":
            asm.feed(finish_reason="stop")
            continue
        data = json.loads(ev.data)
        delta = data["choices"][0].get("delta", {})
        finish = data["choices"][0].get("finish_reason")
        asm.feed(content=delta.get("content", ""), finish_reason=finish)

    print(f"  Assembled text: {asm.text!r}")
    print(f"  Complete: {asm.is_complete}")


# ---------------------------------------------------------------------------
# 6. Provider Client (Fake Transport)
# ---------------------------------------------------------------------------


def demo_provider_client() -> None:
    """Demonstrate the provider client with fake transport."""
    _banner("6. Provider Client (FakeTransport)")

    # Build a fake OpenAI response
    fake_body = json.dumps(
        {
            "choices": [
                {
                    "message": {"role": "assistant", "content": "Paris is the capital of France."},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": 25,
                "completion_tokens": 8,
                "total_tokens": 33,
            },
        }
    ).encode()

    transport = FakeTransport(responses=[HTTPResponse(200, {}, fake_body)])
    provider = OpenAIProvider("fake-key", transport)

    conv = Conversation()
    conv.add(system("You are a helpful assistant."))
    conv.add(user("What is the capital of France?"))

    request = LLMRequest(conversation=conv, model_id="gpt-4o")
    response = provider.complete(request)

    print("  Provider: OpenAI (FakeTransport)")
    print(f"  Response: {response.content!r}")
    print(f"  Finish reason: {response.finish_reason}")
    if response.usage:
        print(f"  Tokens: {response.usage.input_tokens} in / {response.usage.output_tokens} out")
    if response.cost:
        print(f"  Cost: ${response.cost.total_cost:.6f}")

    # Show captured request
    sent = transport.sent_requests[0]
    body = json.loads(sent.body or b"{}")
    print(f"\n  Sent to: {sent.url}")
    print(f"  Model: {body.get('model')}")
    print(f"  Messages: {len(body.get('messages', []))}")


# ---------------------------------------------------------------------------
# 7. Visualization Artifacts
# ---------------------------------------------------------------------------


def demo_visualizations(save_dir: str | None) -> None:
    """Generate Week 4 visualization artifacts."""
    _banner("7. Visualization Artifacts")

    models = [
        MODEL_REGISTRY["gpt-4o"],
        MODEL_REGISTRY["claude-sonnet-4-20250514"],
        MODEL_REGISTRY["gemini-2.0-flash"],
        MODEL_REGISTRY["gemini-1.5-pro"],
        MODEL_REGISTRY["llama3.3:70b"],
    ]
    retry_analyses = compare_strategies(max_attempts=5, num_simulations=5_000)

    artifacts: list[tuple[str, Figure]] = [
        ("cost_comparison", plot_cost_comparison(models)),
        ("context_windows", plot_context_windows(models)),
        ("retry_distributions", plot_retry_distributions(retry_analyses)),
        ("cost_breakdown", plot_cost_breakdown(models)),
        ("capability_matrix", plot_capability_matrix(models)),
    ]

    print(f"  Generated {len(artifacts)} visualization artifacts:")
    for name, fig in artifacts:
        print(f"    - {name}.png")
        save_figure_if_requested(fig, name, save_dir)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    """Run all demonstrations."""
    args = parse_args()

    print("\n" + "=" * 60)
    print("  Week 4: The Modern LLM Landscape & Provider APIs")
    print("=" * 60)

    demo_model_registry()
    demo_messages()
    demo_retry_strategies()
    demo_token_estimation()
    demo_streaming()
    demo_provider_client()
    demo_visualizations(args.save_dir)

    print(f"\n{'=' * 60}")
    print("  Demo complete.")
    print(f"{'=' * 60}\n")


if __name__ == "__main__":
    main()
