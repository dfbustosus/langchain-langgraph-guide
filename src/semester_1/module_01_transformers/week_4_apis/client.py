"""Provider-agnostic LLM client with pluggable transport.

Implements the Strategy pattern for multi-provider LLM access.  Each
provider translates between the common :class:`LLMRequest`/
:class:`LLMResponse` protocol and the provider-specific JSON wire format.

Architecture
------------
The transport layer is decoupled from the provider logic so that
tests can inject a :class:`FakeTransport` that returns canned responses
without any network I/O.

::

    LLMProvider <abstract>
      ├── OpenAIProvider     → OpenAI Chat Completions API
      ├── AnthropicProvider  → Anthropic Messages API
            ├── GoogleProvider     → Google Generative Language API
      └── OllamaProvider     → Ollama REST API (local)

Each provider must implement:

1. ``_build_request``  → translate LLMRequest to HTTP verb + URL + body
2. ``_parse_response`` → translate HTTP body to LLMResponse
3. ``_parse_stream_event`` → translate one SSE event to a delta

References
----------
- OpenAI Chat Completions API (2025)
- Anthropic Messages API (2025)
- Ollama REST API documentation
"""

from __future__ import annotations

import json
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Protocol

from src.semester_1.module_01_transformers.week_4_apis.messages import (
    Conversation,
    ToolCall,
)
from src.semester_1.module_01_transformers.week_4_apis.models import (
    MODEL_REGISTRY,
)
from src.semester_1.module_01_transformers.week_4_apis.retry import (
    RetryConfig,
    retry_delay_for_attempt,
    should_retry,
)
from src.semester_1.module_01_transformers.week_4_apis.streaming import (
    SSEEvent,
    parse_sse_stream,
)
from src.semester_1.module_01_transformers.week_4_apis.tokens import (
    CostTracker,
    RequestCost,
    compute_request_cost,
)

# ---------------------------------------------------------------------------
# Transport abstraction
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class HTTPRequest:
    """Simplified HTTP request descriptor."""

    method: str
    url: str
    headers: dict[str, str]
    body: bytes | None = None


@dataclass(frozen=True)
class HTTPResponse:
    """Simplified HTTP response."""

    status_code: int
    headers: dict[str, str]
    body: bytes


class Transport(Protocol):
    """Interface for HTTP transport.

    By default the client uses stdlib ``urllib``.  Tests inject a
    :class:`FakeTransport` returning pre-defined payloads.
    """

    def send(self, request: HTTPRequest) -> HTTPResponse: ...

    def send_streaming(self, request: HTTPRequest) -> list[bytes]:
        """Return all SSE chunks as a list of byte lines."""
        ...


# ---------------------------------------------------------------------------
# Request / Response types
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LLMRequest:
    """Provider-agnostic completion request.

    Attributes:
        conversation: Message history.
        model_id: Provider-specific model identifier.
        temperature: Sampling temperature (0 = deterministic).
        max_tokens: Maximum completion tokens.
        stream: Request streaming.
        tools: Optional tool schemas (JSON-serialisable dicts).
    """

    conversation: Conversation
    model_id: str
    temperature: float = 0.7
    max_tokens: int = 1024
    stream: bool = False
    tools: list[dict[str, Any]] | None = None


@dataclass(frozen=True)
class TokenUsage:
    """Token counts reported by the provider."""

    input_tokens: int
    output_tokens: int
    total_tokens: int


@dataclass
class LLMResponse:
    """Provider-agnostic completion response.

    Attributes:
        content: Generated text.
        finish_reason: Reason for completion (``stop``, ``length``, ``tool_calls``).
        model_id: Model that produced this response.
        usage: Token usage reported by the provider.
        tool_calls: Tool invocations from the assistant.
        latency_ms: Wall-clock latency in milliseconds.
        cost: Estimated cost if model pricing is available.
    """

    content: str
    finish_reason: str
    model_id: str
    usage: TokenUsage | None = None
    tool_calls: tuple[ToolCall, ...] | None = None
    latency_ms: float = 0.0
    cost: RequestCost | None = None


@dataclass
class StreamDelta:
    """A single token-level delta from a streaming response."""

    content: str = ""
    finish_reason: str | None = None
    tool_call_index: int | None = None
    tool_call_id: str | None = None
    tool_function_name: str | None = None
    tool_function_args: str | None = None


# ---------------------------------------------------------------------------
# Abstract provider
# ---------------------------------------------------------------------------


class LLMProvider(ABC):
    """Abstract base class for LLM API providers.

    Subclasses implement the three abstract methods to handle the
    translation between the common protocol and the provider's wire
    format.  The public ``complete`` method handles retry, cost
    tracking, and latency measurement.
    """

    def __init__(
        self,
        api_key: str,
        transport: Transport,
        *,
        retry_config: RetryConfig | None = None,
        cost_tracker: CostTracker | None = None,
    ) -> None:
        self._api_key = api_key
        self._transport = transport
        self._retry_config = retry_config or RetryConfig()
        self._cost_tracker = cost_tracker

    # ── Abstract interface ────────────────────────────────────────────

    @abstractmethod
    def _build_request(self, req: LLMRequest) -> HTTPRequest:
        """Translate an LLMRequest to the provider-specific HTTP request."""

    @abstractmethod
    def _parse_response(self, body: bytes, model_id: str) -> LLMResponse:
        """Parse the provider-specific response body into an LLMResponse."""

    @abstractmethod
    def _parse_stream_event(self, event: SSEEvent) -> StreamDelta:
        """Parse a single SSE event into a StreamDelta."""

    @abstractmethod
    def provider_name(self) -> str:
        """Human-readable provider name."""

    # ── Public API ────────────────────────────────────────────────────

    def complete(self, request: LLMRequest) -> LLMResponse:
        """Send a completion request with retry and cost tracking.

        Args:
            request: The completion request.

        Returns:
            The provider response.

        Raises:
            RuntimeError: If all retry attempts are exhausted.
        """
        http_req = self._build_request(request)
        config = self._retry_config
        last_status = 0
        prev_delay: float | None = None

        for attempt in range(config.max_attempts):
            t0 = time.monotonic()
            http_resp = self._transport.send(http_req)
            elapsed_ms = (time.monotonic() - t0) * 1000.0
            last_status = http_resp.status_code

            if 200 <= http_resp.status_code < 300:
                resp = self._parse_response(http_resp.body, request.model_id)
                resp.latency_ms = elapsed_ms
                resp = self._attach_cost(resp, request.model_id)
                return resp

            if not should_retry(http_resp.status_code, attempt, config):
                break

            delay = retry_delay_for_attempt(attempt, config, prev_delay)
            prev_delay = delay
            time.sleep(delay)

        msg = (
            f"{self.provider_name()} request failed after "
            f"{config.max_attempts} attempts (last status: {last_status})"
        )
        raise RuntimeError(msg)

    def complete_streaming(self, request: LLMRequest) -> list[StreamDelta]:
        """Send a streaming request and collect all deltas.

        Args:
            request: The completion request (stream flag is forced True).

        Returns:
            List of ``StreamDelta`` objects.
        """
        streaming_req = LLMRequest(
            conversation=request.conversation,
            model_id=request.model_id,
            temperature=request.temperature,
            max_tokens=request.max_tokens,
            stream=True,
            tools=request.tools,
        )
        http_req = self._build_request(streaming_req)
        raw_lines = self._transport.send_streaming(http_req)
        raw_text = b"\n".join(raw_lines).decode("utf-8", errors="replace")
        events = parse_sse_stream(raw_text)
        return [self._parse_stream_event(e) for e in events]

    # ── Private helpers ───────────────────────────────────────────────

    def _attach_cost(self, resp: LLMResponse, model_id: str) -> LLMResponse:
        """Attach cost estimate if model is in the registry."""
        info = MODEL_REGISTRY.get(model_id)
        if info is None or resp.usage is None:
            return resp
        cost = compute_request_cost(
            resp.usage.input_tokens,
            resp.usage.output_tokens,
            info.pricing.input_per_million,
            info.pricing.output_per_million,
        )
        resp.cost = cost
        if self._cost_tracker is not None:
            self._cost_tracker.record(cost)
        return resp


# ---------------------------------------------------------------------------
# OpenAI provider
# ---------------------------------------------------------------------------


class OpenAIProvider(LLMProvider):
    """OpenAI Chat Completions API provider.

    Wire format reference:
        POST https://api.openai.com/v1/chat/completions
        Authorization: Bearer <key>
        Content-Type: application/json
    """

    BASE_URL = "https://api.openai.com/v1"

    def provider_name(self) -> str:
        return "OpenAI"

    def _build_request(self, req: LLMRequest) -> HTTPRequest:
        messages = req.conversation.to_openai_format()
        body: dict[str, Any] = {
            "model": req.model_id,
            "messages": messages,
            "temperature": req.temperature,
            "max_tokens": req.max_tokens,
        }
        if req.stream:
            body["stream"] = True
        if req.tools:
            body["tools"] = req.tools

        return HTTPRequest(
            method="POST",
            url=f"{self.BASE_URL}/chat/completions",
            headers={
                "Authorization": f"Bearer {self._api_key}",
                "Content-Type": "application/json",
            },
            body=json.dumps(body).encode(),
        )

    def _parse_response(self, body: bytes, model_id: str) -> LLMResponse:
        data = json.loads(body)
        choice = data["choices"][0]
        message = choice["message"]

        tool_calls: tuple[ToolCall, ...] | None = None
        if message.get("tool_calls"):
            tool_calls = tuple(
                ToolCall(
                    call_id=tc["id"],
                    function_name=tc["function"]["name"],
                    arguments_json=tc["function"]["arguments"],
                )
                for tc in message["tool_calls"]
            )

        usage = None
        if "usage" in data:
            u = data["usage"]
            usage = TokenUsage(
                input_tokens=u["prompt_tokens"],
                output_tokens=u["completion_tokens"],
                total_tokens=u["total_tokens"],
            )

        return LLMResponse(
            content=message.get("content", ""),
            finish_reason=choice.get("finish_reason", "stop"),
            model_id=model_id,
            usage=usage,
            tool_calls=tool_calls,
        )

    def _parse_stream_event(self, event: SSEEvent) -> StreamDelta:
        if event.data == "[DONE]":
            return StreamDelta(finish_reason="stop")
        data = json.loads(event.data)
        delta = data["choices"][0].get("delta", {})
        finish = data["choices"][0].get("finish_reason")

        sd = StreamDelta(
            content=delta.get("content", ""),
            finish_reason=finish,
        )

        if "tool_calls" in delta:
            tc = delta["tool_calls"][0]
            sd.tool_call_index = tc.get("index")
            sd.tool_call_id = tc.get("id")
            fn = tc.get("function", {})
            sd.tool_function_name = fn.get("name")
            sd.tool_function_args = fn.get("arguments")

        return sd


# ---------------------------------------------------------------------------
# Anthropic provider
# ---------------------------------------------------------------------------


class AnthropicProvider(LLMProvider):
    """Anthropic Messages API provider.

    Wire format reference:
        POST https://api.anthropic.com/v1/messages
        x-api-key: <key>
        anthropic-version: 2023-06-01
        Content-Type: application/json
    """

    BASE_URL = "https://api.anthropic.com/v1"

    def provider_name(self) -> str:
        return "Anthropic"

    def _build_request(self, req: LLMRequest) -> HTTPRequest:
        system_prompt, messages = req.conversation.to_anthropic_format()
        body: dict[str, Any] = {
            "model": req.model_id,
            "messages": messages,
            "max_tokens": req.max_tokens,
        }
        if system_prompt:
            body["system"] = system_prompt
        if req.stream:
            body["stream"] = True
        if req.tools:
            body["tools"] = req.tools

        return HTTPRequest(
            method="POST",
            url=f"{self.BASE_URL}/messages",
            headers={
                "x-api-key": self._api_key,
                "anthropic-version": "2023-06-01",
                "Content-Type": "application/json",
            },
            body=json.dumps(body).encode(),
        )

    def _parse_response(self, body: bytes, model_id: str) -> LLMResponse:
        data = json.loads(body)
        content_blocks = data.get("content", [])
        text_parts: list[str] = []
        tool_calls_list: list[ToolCall] = []

        for block in content_blocks:
            if block["type"] == "text":
                text_parts.append(block["text"])
            elif block["type"] == "tool_use":
                tool_calls_list.append(
                    ToolCall(
                        call_id=block["id"],
                        function_name=block["name"],
                        arguments_json=json.dumps(block["input"]),
                    )
                )

        usage = None
        if "usage" in data:
            u = data["usage"]
            usage = TokenUsage(
                input_tokens=u["input_tokens"],
                output_tokens=u["output_tokens"],
                total_tokens=u["input_tokens"] + u["output_tokens"],
            )

        return LLMResponse(
            content="".join(text_parts),
            finish_reason=data.get("stop_reason", "end_turn"),
            model_id=model_id,
            usage=usage,
            tool_calls=tuple(tool_calls_list) if tool_calls_list else None,
        )

    def _parse_stream_event(self, event: SSEEvent) -> StreamDelta:
        if event.event == "message_stop":
            return StreamDelta(finish_reason="stop")
        if event.event == "content_block_delta":
            data = json.loads(event.data)
            delta = data.get("delta", {})
            return StreamDelta(content=delta.get("text", ""))
        return StreamDelta()


# ---------------------------------------------------------------------------
# Google provider
# ---------------------------------------------------------------------------


class GoogleProvider(LLMProvider):
    """Google Generative Language API provider.

    Wire format reference:
        POST https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent
        ?key=<api_key>
    """

    BASE_URL = "https://generativelanguage.googleapis.com/v1beta"

    def provider_name(self) -> str:
        return "Google"

    def _build_request(self, req: LLMRequest) -> HTTPRequest:
        system_parts: list[str] = []
        contents: list[dict[str, Any]] = []

        for msg in req.conversation.messages:
            if msg.role.value == "system":
                system_parts.append(msg.content)
                continue

            role = "user" if msg.role.value in {"user", "tool"} else "model"
            parts: list[dict[str, Any]] = []
            if msg.content:
                parts.append({"text": msg.content})
            if msg.tool_calls:
                for tc in msg.tool_calls:
                    parts.append(
                        {
                            "functionCall": {
                                "name": tc.function_name,
                                "args": json.loads(tc.arguments_json),
                            }
                        }
                    )
            if not parts:
                parts.append({"text": ""})
            contents.append({"role": role, "parts": parts})

        body: dict[str, Any] = {
            "contents": contents,
            "generationConfig": {
                "temperature": req.temperature,
                "maxOutputTokens": req.max_tokens,
            },
        }
        if system_parts:
            body["systemInstruction"] = {"parts": [{"text": "\n".join(system_parts)}]}
        if req.tools:
            body["tools"] = [{"functionDeclarations": req.tools}]

        return HTTPRequest(
            method="POST",
            url=f"{self.BASE_URL}/models/{req.model_id}:generateContent?key={self._api_key}",
            headers={"Content-Type": "application/json"},
            body=json.dumps(body).encode(),
        )

    def _parse_response(self, body: bytes, model_id: str) -> LLMResponse:
        data = json.loads(body)
        candidate = data["candidates"][0]
        content = candidate.get("content", {})
        parts = content.get("parts", [])

        text_parts: list[str] = []
        tool_calls: list[ToolCall] = []
        for part in parts:
            if "text" in part:
                text_parts.append(part["text"])
            elif "functionCall" in part:
                fn = part["functionCall"]
                tool_calls.append(
                    ToolCall(
                        call_id=fn.get("id", fn["name"]),
                        function_name=fn["name"],
                        arguments_json=json.dumps(fn.get("args", {})),
                    )
                )

        usage = None
        if "usageMetadata" in data:
            meta = data["usageMetadata"]
            usage = TokenUsage(
                input_tokens=meta.get("promptTokenCount", 0),
                output_tokens=meta.get("candidatesTokenCount", 0),
                total_tokens=meta.get("totalTokenCount", 0),
            )

        return LLMResponse(
            content="".join(text_parts),
            finish_reason=str(candidate.get("finishReason", "STOP")).lower(),
            model_id=model_id,
            usage=usage,
            tool_calls=tuple(tool_calls) if tool_calls else None,
        )

    def _parse_stream_event(self, event: SSEEvent) -> StreamDelta:
        if event.data == "[DONE]":
            return StreamDelta(finish_reason="stop")

        data = json.loads(event.data)
        candidate = data.get("candidates", [{}])[0]
        parts = candidate.get("content", {}).get("parts", [])
        text = "".join(part.get("text", "") for part in parts)
        finish_reason = candidate.get("finishReason")
        return StreamDelta(
            content=text, finish_reason=str(finish_reason).lower() if finish_reason else None
        )


# ---------------------------------------------------------------------------
# Ollama provider
# ---------------------------------------------------------------------------


class OllamaProvider(LLMProvider):
    """Ollama local API provider.

    Wire format reference:
        POST http://localhost:11434/api/chat
        Content-Type: application/json
    """

    def __init__(
        self,
        transport: Transport,
        *,
        base_url: str = "http://localhost:11434",
        retry_config: RetryConfig | None = None,
        cost_tracker: CostTracker | None = None,
    ) -> None:
        super().__init__(
            api_key="",
            transport=transport,
            retry_config=retry_config,
            cost_tracker=cost_tracker,
        )
        self._base_url = base_url

    def provider_name(self) -> str:
        return "Ollama"

    def _build_request(self, req: LLMRequest) -> HTTPRequest:
        messages = req.conversation.to_openai_format()
        body: dict[str, Any] = {
            "model": req.model_id,
            "messages": messages,
            "stream": req.stream,
            "options": {"temperature": req.temperature},
        }

        return HTTPRequest(
            method="POST",
            url=f"{self._base_url}/api/chat",
            headers={"Content-Type": "application/json"},
            body=json.dumps(body).encode(),
        )

    def _parse_response(self, body: bytes, model_id: str) -> LLMResponse:
        data = json.loads(body)
        message = data.get("message", {})
        content = message.get("content", "")

        # Ollama reports tokens in eval_count / prompt_eval_count
        prompt_tokens = data.get("prompt_eval_count", 0)
        eval_tokens = data.get("eval_count", 0)
        usage = (
            TokenUsage(
                input_tokens=prompt_tokens,
                output_tokens=eval_tokens,
                total_tokens=prompt_tokens + eval_tokens,
            )
            if prompt_tokens or eval_tokens
            else None
        )

        return LLMResponse(
            content=content,
            finish_reason="stop" if data.get("done", True) else "length",
            model_id=model_id,
            usage=usage,
        )

    def _parse_stream_event(self, event: SSEEvent) -> StreamDelta:
        data = json.loads(event.data)
        message = data.get("message", {})
        return StreamDelta(
            content=message.get("content", ""),
            finish_reason="stop" if data.get("done", False) else None,
        )


# ---------------------------------------------------------------------------
# Fake transport for testing
# ---------------------------------------------------------------------------


@dataclass
class FakeTransport:
    """In-memory transport that returns pre-loaded responses.

    Usage::

        transport = FakeTransport(responses=[
            HTTPResponse(200, {}, b'{"choices": [...]}'),
        ])
        provider = OpenAIProvider("key", transport)
    """

    responses: list[HTTPResponse] = field(default_factory=list)
    streaming_responses: list[list[bytes]] = field(default_factory=list)
    sent_requests: list[HTTPRequest] = field(default_factory=list)
    _call_index: int = 0
    _stream_index: int = 0

    def send(self, request: HTTPRequest) -> HTTPResponse:
        """Return the next pre-loaded response."""
        self.sent_requests.append(request)
        if self._call_index >= len(self.responses):
            return HTTPResponse(status_code=500, headers={}, body=b"no more responses")
        resp = self.responses[self._call_index]
        self._call_index += 1
        return resp

    def send_streaming(self, request: HTTPRequest) -> list[bytes]:
        """Return the next pre-loaded streaming response."""
        self.sent_requests.append(request)
        if self._stream_index >= len(self.streaming_responses):
            return []
        lines = self.streaming_responses[self._stream_index]
        self._stream_index += 1
        return lines
