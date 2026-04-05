"""Week 4: The Modern LLM Landscape & Provider APIs.

This module implements a provider-agnostic LLM client from scratch, with
multi-provider support, streaming, retry with exponential backoff and
jitter, token estimation, and cost tracking.

Modules:
    models: LLM model registry, capability database, and cost estimation
    messages: Type-safe message protocol with OpenAI/Anthropic serialisation
    client: Abstract provider base with OpenAI, Anthropic, Google, Ollama implementations
    retry: Exponential backoff with jitter — mathematical analysis and comparison
    tokens: Token estimation heuristics and cost computation
    streaming: SSE protocol parser and stream assembly
    visualization: Cost and capability comparison charts
"""

from src.semester_1.module_01_transformers.week_4_apis.client import (
    AnthropicProvider,
    FakeTransport,
    GoogleProvider,
    HTTPRequest,
    HTTPResponse,
    LLMProvider,
    LLMRequest,
    LLMResponse,
    OllamaProvider,
    OpenAIProvider,
    StreamDelta,
    TokenUsage,
)
from src.semester_1.module_01_transformers.week_4_apis.messages import (
    Conversation,
    Message,
    MessageRole,
    ToolCall,
    assistant,
    system,
    tool_result,
    user,
)
from src.semester_1.module_01_transformers.week_4_apis.models import (
    MODEL_REGISTRY,
    ModelCapabilities,
    ModelCategory,
    ModelComparison,
    ModelInfo,
    ModelPricing,
    Provider,
    batch_cost_estimate,
    cheapest_capable_model,
    compare_models_for_workload,
    cost_matrix,
    estimate_request_cost,
)
from src.semester_1.module_01_transformers.week_4_apis.retry import (
    JitterStrategy,
    RetryAnalysis,
    RetryConfig,
    compare_strategies,
    compute_delay,
    decorrelated_jitter_delay,
    equal_jitter_delay,
    expected_total_wait,
    exponential_delay,
    full_jitter_delay,
    retry_delay_for_attempt,
    should_retry,
    simulate_retry_delays,
)
from src.semester_1.module_01_transformers.week_4_apis.streaming import (
    SSEEvent,
    StreamAssembler,
    parse_sse_stream,
)
from src.semester_1.module_01_transformers.week_4_apis.tokens import (
    ContentType,
    CostTracker,
    MonthlyEstimate,
    RequestCost,
    compute_request_cost,
    estimate_tokens_by_chars,
    estimate_tokens_by_words,
    estimate_tokens_ensemble,
    estimation_error_analysis,
    project_monthly_cost,
)

__all__ = [
    # models
    "MODEL_REGISTRY",
    # client
    "AnthropicProvider",
    # tokens
    "ContentType",
    # messages
    "Conversation",
    "CostTracker",
    "FakeTransport",
    "GoogleProvider",
    "HTTPRequest",
    "HTTPResponse",
    # retry
    "JitterStrategy",
    "LLMProvider",
    "LLMRequest",
    "LLMResponse",
    "Message",
    "MessageRole",
    "ModelCapabilities",
    "ModelCategory",
    "ModelComparison",
    "ModelInfo",
    "ModelPricing",
    "MonthlyEstimate",
    "OllamaProvider",
    "OpenAIProvider",
    "Provider",
    "RequestCost",
    "RetryAnalysis",
    "RetryConfig",
    # streaming
    "SSEEvent",
    "StreamAssembler",
    "StreamDelta",
    "TokenUsage",
    "ToolCall",
    "assistant",
    "batch_cost_estimate",
    "cheapest_capable_model",
    "compare_models_for_workload",
    "compare_strategies",
    "compute_delay",
    "compute_request_cost",
    "cost_matrix",
    "decorrelated_jitter_delay",
    "equal_jitter_delay",
    "estimate_request_cost",
    "estimate_tokens_by_chars",
    "estimate_tokens_by_words",
    "estimate_tokens_ensemble",
    "estimation_error_analysis",
    "expected_total_wait",
    "exponential_delay",
    "full_jitter_delay",
    "parse_sse_stream",
    "project_monthly_cost",
    "retry_delay_for_attempt",
    "should_retry",
    "simulate_retry_delays",
    "system",
    "tool_result",
    "user",
]
