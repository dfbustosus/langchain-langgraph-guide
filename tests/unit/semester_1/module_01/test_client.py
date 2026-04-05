"""Tests for the provider-agnostic LLM client."""

import json

import pytest

from src.semester_1.module_01_transformers.week_4_apis.client import (
    AnthropicProvider,
    FakeTransport,
    GoogleProvider,
    HTTPRequest,
    HTTPResponse,
    LLMRequest,
    OllamaProvider,
    OpenAIProvider,
)
from src.semester_1.module_01_transformers.week_4_apis.messages import (
    Conversation,
    system,
    user,
)
from src.semester_1.module_01_transformers.week_4_apis.retry import RetryConfig
from src.semester_1.module_01_transformers.week_4_apis.tokens import CostTracker

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _make_openai_response(
    content: str = "Hello!",
    prompt_tokens: int = 10,
    completion_tokens: int = 5,
) -> bytes:
    """Build a fake OpenAI JSON response body."""
    return json.dumps(
        {
            "choices": [
                {
                    "message": {"role": "assistant", "content": content},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            },
        }
    ).encode()


def _make_anthropic_response(
    text: str = "Hello!",
    input_tokens: int = 10,
    output_tokens: int = 5,
) -> bytes:
    """Build a fake Anthropic JSON response body."""
    return json.dumps(
        {
            "content": [{"type": "text", "text": text}],
            "stop_reason": "end_turn",
            "usage": {
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
            },
        }
    ).encode()


def _make_ollama_response(content: str = "Hello!") -> bytes:
    """Build a fake Ollama JSON response body."""
    return json.dumps(
        {
            "message": {"role": "assistant", "content": content},
            "done": True,
            "prompt_eval_count": 10,
            "eval_count": 5,
        }
    ).encode()


def _make_google_response(
    text: str = "Hello!",
    prompt_tokens: int = 10,
    completion_tokens: int = 5,
) -> bytes:
    """Build a fake Google GenAI JSON response body."""
    return json.dumps(
        {
            "candidates": [
                {
                    "content": {"parts": [{"text": text}]},
                    "finishReason": "STOP",
                }
            ],
            "usageMetadata": {
                "promptTokenCount": prompt_tokens,
                "candidatesTokenCount": completion_tokens,
                "totalTokenCount": prompt_tokens + completion_tokens,
            },
        }
    ).encode()


def _make_conversation() -> Conversation:
    conv = Conversation()
    conv.add(system("Be helpful."))
    conv.add(user("Hi"))
    return conv


# ---------------------------------------------------------------------------
# FakeTransport tests
# ---------------------------------------------------------------------------


class TestFakeTransport:
    """Tests for the in-memory test transport."""

    def test_returns_responses_in_order(self) -> None:
        transport = FakeTransport(
            responses=[
                HTTPResponse(200, {}, b"first"),
                HTTPResponse(200, {}, b"second"),
            ]
        )
        r1 = transport.send(HTTPRequest("GET", "http://x", {}))
        r2 = transport.send(HTTPRequest("GET", "http://x", {}))
        assert r1.body == b"first"
        assert r2.body == b"second"

    def test_returns_500_when_exhausted(self) -> None:
        transport = FakeTransport(responses=[])
        r = transport.send(HTTPRequest("GET", "http://x", {}))
        assert r.status_code == 500

    def test_records_sent_requests(self) -> None:
        transport = FakeTransport(responses=[HTTPResponse(200, {}, b"")])
        transport.send(HTTPRequest("POST", "http://example.com", {"X": "Y"}))
        assert len(transport.sent_requests) == 1
        assert transport.sent_requests[0].url == "http://example.com"


# ---------------------------------------------------------------------------
# OpenAI provider tests
# ---------------------------------------------------------------------------


class TestOpenAIProvider:
    """Tests for the OpenAI provider."""

    def test_successful_completion(self) -> None:
        transport = FakeTransport(
            responses=[
                HTTPResponse(200, {}, _make_openai_response("Paris")),
            ]
        )
        provider = OpenAIProvider("key", transport)
        conv = _make_conversation()
        resp = provider.complete(LLMRequest(conv, "gpt-4o"))
        assert resp.content == "Paris"
        assert resp.finish_reason == "stop"

    def test_usage_parsed(self) -> None:
        transport = FakeTransport(
            responses=[
                HTTPResponse(
                    200, {}, _make_openai_response(prompt_tokens=20, completion_tokens=10)
                ),
            ]
        )
        provider = OpenAIProvider("key", transport)
        resp = provider.complete(LLMRequest(_make_conversation(), "gpt-4o"))
        assert resp.usage is not None
        assert resp.usage.input_tokens == 20
        assert resp.usage.output_tokens == 10

    def test_cost_attached_for_known_model(self) -> None:
        transport = FakeTransport(
            responses=[
                HTTPResponse(200, {}, _make_openai_response()),
            ]
        )
        provider = OpenAIProvider("key", transport)
        resp = provider.complete(LLMRequest(_make_conversation(), "gpt-4o"))
        assert resp.cost is not None
        assert resp.cost.total_cost > 0

    def test_request_url(self) -> None:
        transport = FakeTransport(
            responses=[
                HTTPResponse(200, {}, _make_openai_response()),
            ]
        )
        provider = OpenAIProvider("key", transport)
        provider.complete(LLMRequest(_make_conversation(), "gpt-4o"))
        assert "chat/completions" in transport.sent_requests[0].url

    def test_auth_header(self) -> None:
        transport = FakeTransport(
            responses=[
                HTTPResponse(200, {}, _make_openai_response()),
            ]
        )
        provider = OpenAIProvider("test-key-123", transport)
        provider.complete(LLMRequest(_make_conversation(), "gpt-4o"))
        assert transport.sent_requests[0].headers["Authorization"] == "Bearer test-key-123"

    def test_tool_calls_parsed(self) -> None:
        body = json.dumps(
            {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "tc-1",
                                    "type": "function",
                                    "function": {"name": "search", "arguments": '{"q":"test"}'},
                                }
                            ],
                        },
                        "finish_reason": "tool_calls",
                    }
                ],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
            }
        ).encode()
        transport = FakeTransport(responses=[HTTPResponse(200, {}, body)])
        provider = OpenAIProvider("key", transport)
        resp = provider.complete(LLMRequest(_make_conversation(), "gpt-4o"))
        assert resp.tool_calls is not None
        assert resp.tool_calls[0].function_name == "search"


# ---------------------------------------------------------------------------
# Anthropic provider tests
# ---------------------------------------------------------------------------


class TestAnthropicProvider:
    """Tests for the Anthropic provider."""

    def test_successful_completion(self) -> None:
        transport = FakeTransport(
            responses=[
                HTTPResponse(200, {}, _make_anthropic_response("Bonjour")),
            ]
        )
        provider = AnthropicProvider("key", transport)
        resp = provider.complete(LLMRequest(_make_conversation(), "claude-sonnet-4-20250514"))
        assert resp.content == "Bonjour"

    def test_usage_parsed(self) -> None:
        transport = FakeTransport(
            responses=[
                HTTPResponse(200, {}, _make_anthropic_response(input_tokens=15, output_tokens=8)),
            ]
        )
        provider = AnthropicProvider("key", transport)
        resp = provider.complete(LLMRequest(_make_conversation(), "claude-sonnet-4-20250514"))
        assert resp.usage is not None
        assert resp.usage.input_tokens == 15

    def test_api_key_header(self) -> None:
        transport = FakeTransport(
            responses=[
                HTTPResponse(200, {}, _make_anthropic_response()),
            ]
        )
        provider = AnthropicProvider("my-key", transport)
        provider.complete(LLMRequest(_make_conversation(), "claude-sonnet-4-20250514"))
        assert transport.sent_requests[0].headers["x-api-key"] == "my-key"

    def test_anthropic_version_header(self) -> None:
        transport = FakeTransport(
            responses=[
                HTTPResponse(200, {}, _make_anthropic_response()),
            ]
        )
        provider = AnthropicProvider("key", transport)
        provider.complete(LLMRequest(_make_conversation(), "claude-sonnet-4-20250514"))
        assert "anthropic-version" in transport.sent_requests[0].headers

    def test_tool_use_parsed(self) -> None:
        body = json.dumps(
            {
                "content": [
                    {"type": "text", "text": "Let me search."},
                    {
                        "type": "tool_use",
                        "id": "tu-1",
                        "name": "search",
                        "input": {"query": "test"},
                    },
                ],
                "stop_reason": "tool_use",
                "usage": {"input_tokens": 10, "output_tokens": 5},
            }
        ).encode()
        transport = FakeTransport(responses=[HTTPResponse(200, {}, body)])
        provider = AnthropicProvider("key", transport)
        resp = provider.complete(LLMRequest(_make_conversation(), "claude-sonnet-4-20250514"))
        assert resp.tool_calls is not None
        assert resp.tool_calls[0].function_name == "search"


# ---------------------------------------------------------------------------
# Ollama provider tests
# ---------------------------------------------------------------------------


class TestOllamaProvider:
    """Tests for the Ollama local provider."""

    def test_successful_completion(self) -> None:
        transport = FakeTransport(
            responses=[
                HTTPResponse(200, {}, _make_ollama_response("Hello local!")),
            ]
        )
        provider = OllamaProvider(transport)
        resp = provider.complete(LLMRequest(_make_conversation(), "llama3.3:70b"))
        assert resp.content == "Hello local!"

    def test_no_api_key_needed(self) -> None:
        transport = FakeTransport(
            responses=[
                HTTPResponse(200, {}, _make_ollama_response()),
            ]
        )
        provider = OllamaProvider(transport)
        provider.complete(LLMRequest(_make_conversation(), "llama3.3:70b"))
        assert "Authorization" not in transport.sent_requests[0].headers

    def test_custom_base_url(self) -> None:
        transport = FakeTransport(
            responses=[
                HTTPResponse(200, {}, _make_ollama_response()),
            ]
        )
        provider = OllamaProvider(transport, base_url="http://gpu.local:11434")
        provider.complete(LLMRequest(_make_conversation(), "llama3.3:70b"))
        assert "gpu.local" in transport.sent_requests[0].url


# ---------------------------------------------------------------------------
# Google provider tests
# ---------------------------------------------------------------------------


class TestGoogleProvider:
    """Tests for the Google provider."""

    def test_successful_completion(self) -> None:
        transport = FakeTransport(responses=[HTTPResponse(200, {}, _make_google_response("Hola"))])
        provider = GoogleProvider("key", transport)
        resp = provider.complete(LLMRequest(_make_conversation(), "gemini-1.5-pro"))
        assert resp.content == "Hola"

    def test_usage_parsed(self) -> None:
        transport = FakeTransport(
            responses=[
                HTTPResponse(200, {}, _make_google_response(prompt_tokens=15, completion_tokens=8))
            ]
        )
        provider = GoogleProvider("key", transport)
        resp = provider.complete(LLMRequest(_make_conversation(), "gemini-1.5-pro"))
        assert resp.usage is not None
        assert resp.usage.input_tokens == 15
        assert resp.usage.output_tokens == 8

    def test_request_url_contains_api_key(self) -> None:
        transport = FakeTransport(responses=[HTTPResponse(200, {}, _make_google_response())])
        provider = GoogleProvider("abc123", transport)
        provider.complete(LLMRequest(_make_conversation(), "gemini-1.5-pro"))
        assert "key=abc123" in transport.sent_requests[0].url

    def test_system_instruction_separated_from_contents(self) -> None:
        transport = FakeTransport(responses=[HTTPResponse(200, {}, _make_google_response())])
        provider = GoogleProvider("key", transport)
        provider.complete(LLMRequest(_make_conversation(), "gemini-1.5-pro"))
        body = json.loads(transport.sent_requests[0].body or b"{}")
        assert body["systemInstruction"]["parts"][0]["text"] == "Be helpful."
        assert len(body["contents"]) == 1


# ---------------------------------------------------------------------------
# Retry tests
# ---------------------------------------------------------------------------


class TestProviderRetry:
    """Tests for retry behaviour in providers."""

    def test_retry_on_429(self) -> None:
        transport = FakeTransport(
            responses=[
                HTTPResponse(429, {}, b"rate limited"),
                HTTPResponse(200, {}, _make_openai_response("ok")),
            ]
        )
        config = RetryConfig(max_attempts=3, base_delay=0.001, max_delay=0.01)
        provider = OpenAIProvider("key", transport, retry_config=config)
        resp = provider.complete(LLMRequest(_make_conversation(), "gpt-4o"))
        assert resp.content == "ok"
        assert len(transport.sent_requests) == 2

    def test_retry_on_500(self) -> None:
        transport = FakeTransport(
            responses=[
                HTTPResponse(500, {}, b"error"),
                HTTPResponse(200, {}, _make_openai_response("recovered")),
            ]
        )
        config = RetryConfig(max_attempts=3, base_delay=0.001, max_delay=0.01)
        provider = OpenAIProvider("key", transport, retry_config=config)
        resp = provider.complete(LLMRequest(_make_conversation(), "gpt-4o"))
        assert resp.content == "recovered"

    def test_exhausted_retries_raises(self) -> None:
        transport = FakeTransport(
            responses=[
                HTTPResponse(500, {}, b"err"),
                HTTPResponse(500, {}, b"err"),
                HTTPResponse(500, {}, b"err"),
            ]
        )
        config = RetryConfig(max_attempts=3, base_delay=0.001, max_delay=0.01)
        provider = OpenAIProvider("key", transport, retry_config=config)
        with pytest.raises(RuntimeError, match="failed after"):
            provider.complete(LLMRequest(_make_conversation(), "gpt-4o"))

    def test_no_retry_on_400(self) -> None:
        transport = FakeTransport(
            responses=[
                HTTPResponse(400, {}, b"bad request"),
            ]
        )
        config = RetryConfig(max_attempts=3, base_delay=0.001)
        provider = OpenAIProvider("key", transport, retry_config=config)
        with pytest.raises(RuntimeError):
            provider.complete(LLMRequest(_make_conversation(), "gpt-4o"))
        assert len(transport.sent_requests) == 1  # no retry


# ---------------------------------------------------------------------------
# Cost tracking integration
# ---------------------------------------------------------------------------


class TestCostTrackerIntegration:
    """Tests for cost tracker integration with providers."""

    def test_tracker_records_requests(self) -> None:
        tracker = CostTracker()
        transport = FakeTransport(
            responses=[
                HTTPResponse(200, {}, _make_openai_response()),
                HTTPResponse(200, {}, _make_openai_response()),
            ]
        )
        provider = OpenAIProvider("key", transport, cost_tracker=tracker)
        provider.complete(LLMRequest(_make_conversation(), "gpt-4o"))
        provider.complete(LLMRequest(_make_conversation(), "gpt-4o"))
        assert tracker.request_count == 2
        assert tracker.total_cost > 0
