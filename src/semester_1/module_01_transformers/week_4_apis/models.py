"""LLM Model Registry and Capability Database.

Provides a structured catalog of major LLM providers and models as of
2025-2026, with pricing, context windows, capability flags, and utility
functions for model selection and cost estimation.

Model Selection Theory
----------------------
Model selection is a multi-objective optimization problem.  Given a set of
models M and evaluation criteria (cost, latency, quality, compliance), the
optimal model m* satisfies:

    m* = argmin_{m in M}  w_c * C(m) + w_l * L(m)
         subject to Q(m) >= Q_min, Caps(m) ⊇ Required

where C is the cost function, L is latency, Q is quality, and Caps is the
capability set.  In practice, organizations maintain a *model routing table*
mapping task types to models.

Industry data (2025):
- 75%+ of enterprises use multiple LLM providers
- Cost varies by 100x across providers for equivalent tasks
- Context windows range from 8K to 2M tokens

References
----------
- OpenAI API Pricing (2025)
- Anthropic API Pricing (2025)
- Meta LLaMA 3 Model Card (2024)
- "The State of AI Agent Engineering" (LangChain survey, 2025)
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, auto
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from numpy.typing import NDArray


# ---------------------------------------------------------------------------
# Enumerations
# ---------------------------------------------------------------------------


class Provider(Enum):
    """LLM provider identifier."""

    OPENAI = auto()
    ANTHROPIC = auto()
    GOOGLE = auto()
    META = auto()
    MISTRAL = auto()
    DEEPSEEK = auto()
    QWEN = auto()
    OLLAMA_LOCAL = auto()


class ModelCategory(Enum):
    """Model capability tier."""

    FLAGSHIP = auto()
    REASONING = auto()
    STANDARD = auto()
    SMALL = auto()
    OPEN_SOURCE = auto()


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ModelPricing:
    """Per-token pricing in USD per million tokens.

    Attributes:
        input_per_million: Cost per 1M input (prompt) tokens.
        output_per_million: Cost per 1M output (completion) tokens.
        cached_input_per_million: Cost per 1M cached/repeated input tokens.
    """

    input_per_million: float
    output_per_million: float
    cached_input_per_million: float | None = None


@dataclass(frozen=True)
class ModelCapabilities:
    """Feature flags for a model.

    Attributes:
        supports_tools: Function/tool calling.
        supports_streaming: Token-level streaming.
        supports_vision: Image input understanding.
        supports_structured_output: Native JSON-schema output.
        supports_system_prompt: System role messages.
        max_output_tokens: Maximum tokens per completion.
    """

    supports_tools: bool
    supports_streaming: bool
    supports_vision: bool
    supports_structured_output: bool
    supports_system_prompt: bool
    max_output_tokens: int


@dataclass(frozen=True)
class ModelInfo:
    """Complete record for a single model.

    Attributes:
        model_id: Provider-specific model identifier string.
        display_name: Human-readable name.
        provider: LLM provider.
        category: Capability tier.
        context_window: Maximum input+output tokens.
        pricing: Per-token costs.
        capabilities: Feature support flags.
        parameters_billions: Approximate parameter count (None if unknown).
    """

    model_id: str
    display_name: str
    provider: Provider
    category: ModelCategory
    context_window: int
    pricing: ModelPricing
    capabilities: ModelCapabilities
    parameters_billions: float | None = None


# ---------------------------------------------------------------------------
# Model Registry (2025-2026 snapshot)
# ---------------------------------------------------------------------------


def _build_registry() -> dict[str, ModelInfo]:
    """Construct the model registry."""
    models: list[ModelInfo] = [
        # OpenAI
        ModelInfo(
            model_id="gpt-4o",
            display_name="GPT-4o",
            provider=Provider.OPENAI,
            category=ModelCategory.FLAGSHIP,
            context_window=128_000,
            pricing=ModelPricing(2.50, 10.00, 1.25),
            capabilities=ModelCapabilities(
                supports_tools=True,
                supports_streaming=True,
                supports_vision=True,
                supports_structured_output=True,
                supports_system_prompt=True,
                max_output_tokens=16_384,
            ),
        ),
        ModelInfo(
            model_id="gpt-4o-mini",
            display_name="GPT-4o mini",
            provider=Provider.OPENAI,
            category=ModelCategory.SMALL,
            context_window=128_000,
            pricing=ModelPricing(0.15, 0.60, 0.075),
            capabilities=ModelCapabilities(
                supports_tools=True,
                supports_streaming=True,
                supports_vision=True,
                supports_structured_output=True,
                supports_system_prompt=True,
                max_output_tokens=16_384,
            ),
        ),
        ModelInfo(
            model_id="o3",
            display_name="o3 (reasoning)",
            provider=Provider.OPENAI,
            category=ModelCategory.REASONING,
            context_window=200_000,
            pricing=ModelPricing(10.00, 40.00, 2.50),
            capabilities=ModelCapabilities(
                supports_tools=True,
                supports_streaming=True,
                supports_vision=True,
                supports_structured_output=True,
                supports_system_prompt=True,
                max_output_tokens=100_000,
            ),
        ),
        ModelInfo(
            model_id="o1",
            display_name="o1",
            provider=Provider.OPENAI,
            category=ModelCategory.REASONING,
            context_window=200_000,
            pricing=ModelPricing(15.00, 60.00, 7.50),
            capabilities=ModelCapabilities(
                supports_tools=True,
                supports_streaming=True,
                supports_vision=True,
                supports_structured_output=True,
                supports_system_prompt=True,
                max_output_tokens=100_000,
            ),
        ),
        # Anthropic
        ModelInfo(
            model_id="claude-sonnet-4-20250514",
            display_name="Claude Sonnet 4",
            provider=Provider.ANTHROPIC,
            category=ModelCategory.FLAGSHIP,
            context_window=200_000,
            pricing=ModelPricing(3.00, 15.00, 0.30),
            capabilities=ModelCapabilities(
                supports_tools=True,
                supports_streaming=True,
                supports_vision=True,
                supports_structured_output=True,
                supports_system_prompt=True,
                max_output_tokens=64_000,
            ),
        ),
        ModelInfo(
            model_id="claude-haiku-3-5",
            display_name="Claude 3.5 Haiku",
            provider=Provider.ANTHROPIC,
            category=ModelCategory.SMALL,
            context_window=200_000,
            pricing=ModelPricing(0.80, 4.00, 0.08),
            capabilities=ModelCapabilities(
                supports_tools=True,
                supports_streaming=True,
                supports_vision=True,
                supports_structured_output=True,
                supports_system_prompt=True,
                max_output_tokens=8_192,
            ),
        ),
        # Google
        ModelInfo(
            model_id="gemini-2.0-flash",
            display_name="Gemini 2.0 Flash",
            provider=Provider.GOOGLE,
            category=ModelCategory.STANDARD,
            context_window=1_000_000,
            pricing=ModelPricing(0.10, 0.40, 0.025),
            capabilities=ModelCapabilities(
                supports_tools=True,
                supports_streaming=True,
                supports_vision=True,
                supports_structured_output=True,
                supports_system_prompt=True,
                max_output_tokens=8_192,
            ),
        ),
        ModelInfo(
            model_id="gemini-1.5-pro",
            display_name="Gemini 1.5 Pro",
            provider=Provider.GOOGLE,
            category=ModelCategory.FLAGSHIP,
            context_window=2_000_000,
            pricing=ModelPricing(1.25, 5.00, 0.3125),
            capabilities=ModelCapabilities(
                supports_tools=True,
                supports_streaming=True,
                supports_vision=True,
                supports_structured_output=True,
                supports_system_prompt=True,
                max_output_tokens=8_192,
            ),
        ),
        # Open-source (Ollama local pricing = 0)
        ModelInfo(
            model_id="llama3.3:70b",
            display_name="Llama 3.3 70B",
            provider=Provider.OLLAMA_LOCAL,
            category=ModelCategory.OPEN_SOURCE,
            context_window=128_000,
            pricing=ModelPricing(0.0, 0.0),
            capabilities=ModelCapabilities(
                supports_tools=True,
                supports_streaming=True,
                supports_vision=False,
                supports_structured_output=True,
                supports_system_prompt=True,
                max_output_tokens=4_096,
            ),
            parameters_billions=70.0,
        ),
        ModelInfo(
            model_id="mistral-large-latest",
            display_name="Mistral Large",
            provider=Provider.MISTRAL,
            category=ModelCategory.FLAGSHIP,
            context_window=128_000,
            pricing=ModelPricing(2.00, 6.00),
            capabilities=ModelCapabilities(
                supports_tools=True,
                supports_streaming=True,
                supports_vision=True,
                supports_structured_output=True,
                supports_system_prompt=True,
                max_output_tokens=8_192,
            ),
        ),
        ModelInfo(
            model_id="deepseek-r1",
            display_name="DeepSeek-R1",
            provider=Provider.DEEPSEEK,
            category=ModelCategory.REASONING,
            context_window=128_000,
            pricing=ModelPricing(0.55, 2.19),
            capabilities=ModelCapabilities(
                supports_tools=False,
                supports_streaming=True,
                supports_vision=False,
                supports_structured_output=False,
                supports_system_prompt=True,
                max_output_tokens=8_192,
            ),
            parameters_billions=671.0,
        ),
        ModelInfo(
            model_id="qwen2.5:72b",
            display_name="Qwen 2.5 72B",
            provider=Provider.QWEN,
            category=ModelCategory.OPEN_SOURCE,
            context_window=128_000,
            pricing=ModelPricing(0.0, 0.0),
            capabilities=ModelCapabilities(
                supports_tools=True,
                supports_streaming=True,
                supports_vision=False,
                supports_structured_output=True,
                supports_system_prompt=True,
                max_output_tokens=8_192,
            ),
            parameters_billions=72.0,
        ),
    ]
    return {m.model_id: m for m in models}


MODEL_REGISTRY: dict[str, ModelInfo] = _build_registry()


# ---------------------------------------------------------------------------
# Cost estimation
# ---------------------------------------------------------------------------


def estimate_request_cost(
    model: ModelInfo,
    input_tokens: int,
    output_tokens: int,
    *,
    use_cache: bool = False,
) -> float:
    """Estimate USD cost for a single LLM request.

    .. math::
        \\text{cost} = \\frac{n_{\\text{in}} \\cdot p_{\\text{in}}}{10^6}
                      + \\frac{n_{\\text{out}} \\cdot p_{\\text{out}}}{10^6}

    Args:
        model: Model to use.
        input_tokens: Number of prompt tokens.
        output_tokens: Number of completion tokens.
        use_cache: Use cached-input pricing if available.

    Returns:
        Estimated cost in USD.
    """
    in_price = model.pricing.input_per_million
    if use_cache and model.pricing.cached_input_per_million is not None:
        in_price = model.pricing.cached_input_per_million
    return (input_tokens * in_price + output_tokens * model.pricing.output_per_million) / 1e6


def batch_cost_estimate(
    model: ModelInfo,
    requests: list[tuple[int, int]],
    *,
    use_cache: bool = False,
) -> float:
    """Total cost for a batch of requests.

    Args:
        model: Model to use.
        requests: List of (input_tokens, output_tokens) per request.
        use_cache: Use cached-input pricing if available.

    Returns:
        Total cost in USD.
    """
    return sum(
        estimate_request_cost(model, inp, out, use_cache=use_cache) for inp, out in requests
    )


# ---------------------------------------------------------------------------
# Model comparison
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ModelComparison:
    """Side-by-side comparison of two models for a given workload."""

    model_a: str
    model_b: str
    cost_a: float
    cost_b: float
    cost_ratio: float
    context_fits_a: bool
    context_fits_b: bool


def compare_models_for_workload(
    model_a: ModelInfo,
    model_b: ModelInfo,
    input_tokens: int,
    output_tokens: int,
) -> ModelComparison:
    """Compare two models on cost and context fit for a workload.

    Args:
        model_a: First model.
        model_b: Second model.
        input_tokens: Prompt token count.
        output_tokens: Expected completion tokens.

    Returns:
        Comparison record.
    """
    cost_a = estimate_request_cost(model_a, input_tokens, output_tokens)
    cost_b = estimate_request_cost(model_b, input_tokens, output_tokens)
    total = input_tokens + output_tokens
    return ModelComparison(
        model_a=model_a.model_id,
        model_b=model_b.model_id,
        cost_a=cost_a,
        cost_b=cost_b,
        cost_ratio=cost_a / cost_b if cost_b > 0 else float("inf"),
        context_fits_a=total <= model_a.context_window,
        context_fits_b=total <= model_b.context_window,
    )


def cost_matrix(
    models: list[ModelInfo],
    input_tokens: int,
    output_tokens: int,
) -> NDArray[np.floating]:
    """Build a cost vector for multiple models.

    Args:
        models: Models to compare.
        input_tokens: Prompt tokens.
        output_tokens: Completion tokens.

    Returns:
        Array of shape ``(len(models),)`` with per-request costs.
    """
    costs = [estimate_request_cost(m, input_tokens, output_tokens) for m in models]
    return np.array(costs, dtype=np.float64)


def cheapest_capable_model(
    required_capabilities: set[str],
    input_tokens: int,
    output_tokens: int,
    registry: dict[str, ModelInfo] | None = None,
) -> ModelInfo | None:
    """Select the lowest-cost model that satisfies capability requirements.

    Args:
        required_capabilities: Set of required capability names (e.g.
            ``{"supports_tools", "supports_vision"}``).
        input_tokens: Expected prompt tokens.
        output_tokens: Expected completion tokens.
        registry: Model registry to search (defaults to global registry).

    Returns:
        Cheapest qualifying model, or ``None`` if no model qualifies.
    """
    if registry is None:
        registry = MODEL_REGISTRY

    candidates: list[tuple[float, ModelInfo]] = []
    for model in registry.values():
        total = input_tokens + output_tokens
        if total > model.context_window:
            continue
        caps = model.capabilities
        cap_map: dict[str, bool] = {
            "supports_tools": caps.supports_tools,
            "supports_streaming": caps.supports_streaming,
            "supports_vision": caps.supports_vision,
            "supports_structured_output": caps.supports_structured_output,
            "supports_system_prompt": caps.supports_system_prompt,
        }
        if all(cap_map.get(c, False) for c in required_capabilities):
            cost = estimate_request_cost(model, input_tokens, output_tokens)
            candidates.append((cost, model))

    if not candidates:
        return None
    candidates.sort(key=lambda t: t[0])
    return candidates[0][1]
