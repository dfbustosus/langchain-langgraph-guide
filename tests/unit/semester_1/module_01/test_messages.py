"""Tests for the message protocol and conversation management."""

import pytest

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


class TestMessageCreation:
    """Tests for message factory functions."""

    def test_system_message(self) -> None:
        msg = system("Be helpful.")
        assert msg.role == MessageRole.SYSTEM
        assert msg.content == "Be helpful."

    def test_user_message(self) -> None:
        msg = user("Hello")
        assert msg.role == MessageRole.USER
        assert msg.content == "Hello"

    def test_assistant_message(self) -> None:
        msg = assistant("Hi there")
        assert msg.role == MessageRole.ASSISTANT
        assert msg.content == "Hi there"

    def test_tool_result_message(self) -> None:
        msg = tool_result("call-1", '{"result": 42}')
        assert msg.role == MessageRole.TOOL
        assert msg.tool_call_id == "call-1"

    def test_assistant_with_tool_calls(self) -> None:
        tc = ToolCall("tc-1", "get_weather", '{"city": "Paris"}')
        msg = assistant("", tool_calls=(tc,))
        assert msg.tool_calls is not None
        assert len(msg.tool_calls) == 1
        assert msg.tool_calls[0].function_name == "get_weather"

    def test_message_is_frozen(self) -> None:
        msg = user("test")
        with pytest.raises(AttributeError):
            msg.content = "modified"  # type: ignore[misc]


class TestConversation:
    """Tests for conversation management."""

    def test_add_messages(self) -> None:
        conv = Conversation()
        conv.add(system("sys"))
        conv.add(user("hi"))
        assert len(conv) == 2

    def test_add_user_shortcut(self) -> None:
        conv = Conversation()
        conv.add_user("hello")
        assert conv.messages[0].role == MessageRole.USER

    def test_add_assistant_shortcut(self) -> None:
        conv = Conversation()
        conv.add_assistant("hi")
        assert conv.messages[0].role == MessageRole.ASSISTANT

    def test_estimate_tokens_positive(self) -> None:
        conv = Conversation()
        conv.add(user("Hello world"))
        assert conv.estimate_tokens() > 0

    def test_estimate_tokens_scales(self) -> None:
        short = Conversation()
        short.add(user("Hi"))
        long = Conversation()
        long.add(user("This is a much longer message with many more words"))
        assert long.estimate_tokens() > short.estimate_tokens()


class TestConversationTruncation:
    """Tests for token-budget truncation."""

    def test_truncation_keeps_system(self) -> None:
        conv = Conversation()
        conv.add(system("System prompt"))
        conv.add(user("Message 1"))
        conv.add(assistant("Response 1"))
        conv.add(user("Message 2"))
        truncated = conv.truncate_to_budget(20)
        roles = [m.role for m in truncated.messages]
        assert MessageRole.SYSTEM in roles

    def test_truncation_keeps_recent(self) -> None:
        conv = Conversation()
        conv.add(system("sys"))
        for i in range(10):
            conv.add(user(f"Message {i}"))
        truncated = conv.truncate_to_budget(30)
        assert len(truncated) < len(conv)
        # Should keep latest messages
        last = truncated.messages[-1]
        assert last.role == MessageRole.USER

    def test_truncation_respects_budget(self) -> None:
        conv = Conversation()
        conv.add(system("sys"))
        for i in range(20):
            conv.add(user(f"Long message number {i} with extra words"))
        truncated = conv.truncate_to_budget(50)
        assert truncated.estimate_tokens() <= 60  # tolerance for rough estimate


class TestOpenAISerialization:
    """Tests for OpenAI format serialisation."""

    def test_basic_format(self) -> None:
        conv = Conversation()
        conv.add(system("Be helpful."))
        conv.add(user("Hello"))
        result = conv.to_openai_format()
        assert len(result) == 2
        assert result[0]["role"] == "system"
        assert result[0]["content"] == "Be helpful."
        assert result[1]["role"] == "user"

    def test_tool_calls_included(self) -> None:
        tc = ToolCall("tc-1", "fn", '{"a": 1}')
        conv = Conversation()
        conv.add(assistant("", tool_calls=(tc,)))
        result = conv.to_openai_format()
        assert "tool_calls" in result[0]
        assert result[0]["tool_calls"][0]["id"] == "tc-1"

    def test_tool_result_has_id(self) -> None:
        conv = Conversation()
        conv.add(tool_result("tc-1", "result"))
        result = conv.to_openai_format()
        assert result[0]["tool_call_id"] == "tc-1"

    def test_name_included_when_set(self) -> None:
        msg = Message(role=MessageRole.USER, content="hi", name="Alice")
        conv = Conversation(messages=[msg])
        result = conv.to_openai_format()
        assert result[0]["name"] == "Alice"


class TestAnthropicSerialization:
    """Tests for Anthropic format serialisation."""

    def test_system_extracted(self) -> None:
        conv = Conversation()
        conv.add(system("Be helpful."))
        conv.add(user("Hello"))
        sys_prompt, msgs = conv.to_anthropic_format()
        assert sys_prompt == "Be helpful."
        assert len(msgs) == 1
        assert msgs[0]["role"] == "user"

    def test_multiple_system_concatenated(self) -> None:
        conv = Conversation()
        conv.add(system("Rule 1"))
        conv.add(system("Rule 2"))
        conv.add(user("Hi"))
        sys_prompt, _ = conv.to_anthropic_format()
        assert "Rule 1" in sys_prompt
        assert "Rule 2" in sys_prompt

    def test_tool_result_as_user_message(self) -> None:
        conv = Conversation()
        conv.add(tool_result("tc-1", "42"))
        _, msgs = conv.to_anthropic_format()
        assert msgs[0]["role"] == "user"
        content = msgs[0]["content"]
        assert isinstance(content, list)
        assert content[0]["type"] == "tool_result"

    def test_assistant_tool_use_blocks(self) -> None:
        tc = ToolCall("tc-1", "search", '{"q": "test"}')
        conv = Conversation()
        conv.add(assistant("Let me search.", tool_calls=(tc,)))
        _, msgs = conv.to_anthropic_format()
        content = msgs[0]["content"]
        assert isinstance(content, list)
        types = [b["type"] for b in content]
        assert "text" in types
        assert "tool_use" in types
