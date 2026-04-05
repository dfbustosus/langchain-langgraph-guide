"""Type-safe message protocol for multi-provider LLM communication.

Implements a unified message format compatible with the OpenAI Chat
Completions API and Anthropic Messages API, including tool calls,
multi-modal content, and conversation management with token budgets.

Message Protocol Theory
-----------------------
LLM APIs operate on *message sequences* where each message has a role
and content.  The core roles are universal across providers:

    System → establishes behavioural constraints
    User → human input
    Assistant → model output
    Tool → results from tool execution

Differences across providers arise in:
- System prompt placement (OpenAI: first message; Anthropic: separate field)
- Tool call format (OpenAI: ``tool_calls`` list; Anthropic: ``content`` blocks)
- Multi-modal encoding (base64 in OpenAI; media blocks in Anthropic)

A provider-agnostic abstraction must normalise these differences while
preserving full fidelity when serialising to each provider's wire format.

Token Budget Management
-----------------------
Given a context window of size W and a desired output budget of O tokens,
the input budget is at most W - O.  When conversation history exceeds
this budget, messages must be pruned.  Common strategies:

    1. Truncation: remove oldest messages
    2. Summarisation: replace old messages with a summary
    3. Priority: always keep system + latest N user messages

References
----------
- OpenAI Chat Completions API (2025)
- Anthropic Messages API (2025)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

# ---------------------------------------------------------------------------
# Roles and content types
# ---------------------------------------------------------------------------


class MessageRole(Enum):
    """Standard message roles across providers."""

    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"
    TOOL = "tool"


# ---------------------------------------------------------------------------
# Tool calls
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ToolCall:
    """A tool invocation requested by the assistant.

    Attributes:
        call_id: Unique identifier for this call (used to match results).
        function_name: Name of the function to invoke.
        arguments_json: JSON-encoded argument string.
    """

    call_id: str
    function_name: str
    arguments_json: str


# ---------------------------------------------------------------------------
# Messages
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Message:
    """A single message in a conversation.

    Attributes:
        role: Sender role.
        content: Text content of the message.
        name: Optional sender name (for multi-agent scenarios).
        tool_calls: Tool invocations (only for assistant messages).
        tool_call_id: ID of the tool call this message responds to
            (only for tool-role messages).
    """

    role: MessageRole
    content: str
    name: str | None = None
    tool_calls: tuple[ToolCall, ...] | None = None
    tool_call_id: str | None = None


def system(content: str) -> Message:
    """Create a system message."""
    return Message(role=MessageRole.SYSTEM, content=content)


def user(content: str) -> Message:
    """Create a user message."""
    return Message(role=MessageRole.USER, content=content)


def assistant(content: str, *, tool_calls: tuple[ToolCall, ...] | None = None) -> Message:
    """Create an assistant message."""
    return Message(role=MessageRole.ASSISTANT, content=content, tool_calls=tool_calls)


def tool_result(call_id: str, content: str) -> Message:
    """Create a tool result message."""
    return Message(role=MessageRole.TOOL, content=content, tool_call_id=call_id)


# ---------------------------------------------------------------------------
# Token estimation (rough, tokenizer-independent)
# ---------------------------------------------------------------------------


def _estimate_message_tokens(msg: Message) -> int:
    """Rough token count for a message using the ~4 chars/token heuristic.

    Each message also incurs a fixed overhead of ~4 tokens for role and
    formatting (observed empirically across OpenAI and Anthropic).
    """
    overhead = 4
    text_tokens = max(1, len(msg.content) // 4)
    tool_tokens = 0
    if msg.tool_calls:
        for tc in msg.tool_calls:
            tool_tokens += len(tc.function_name) // 4 + len(tc.arguments_json) // 4 + 3
    return overhead + text_tokens + tool_tokens


# ---------------------------------------------------------------------------
# Conversation
# ---------------------------------------------------------------------------


@dataclass
class Conversation:
    """Ordered sequence of messages with token-budget management.

    Attributes:
        messages: The message list.
    """

    messages: list[Message] = field(default_factory=list)

    # ── Mutators ──────────────────────────────────────────────────────

    def add(self, msg: Message) -> None:
        """Append a message."""
        self.messages.append(msg)

    def add_user(self, content: str) -> None:
        """Append a user message."""
        self.add(user(content))

    def add_assistant(self, content: str) -> None:
        """Append an assistant message."""
        self.add(assistant(content))

    # ── Token management ──────────────────────────────────────────────

    def estimate_tokens(self) -> int:
        """Estimate total token count across all messages."""
        return sum(_estimate_message_tokens(m) for m in self.messages)

    def truncate_to_budget(self, max_tokens: int) -> Conversation:
        """Return a new conversation truncated to fit within *max_tokens*.

        Strategy: always keep the system message (if present) and the most
        recent messages that fit within the budget.

        Args:
            max_tokens: Maximum token budget.

        Returns:
            A new Conversation that fits within *max_tokens*.
        """
        system_msgs = [m for m in self.messages if m.role == MessageRole.SYSTEM]
        non_system = [m for m in self.messages if m.role != MessageRole.SYSTEM]

        budget = max_tokens
        kept: list[Message] = []

        # Reserve space for system messages
        for sm in system_msgs:
            budget -= _estimate_message_tokens(sm)
            kept.append(sm)

        # Add non-system messages from newest to oldest
        selected: list[Message] = []
        for msg in reversed(non_system):
            cost = _estimate_message_tokens(msg)
            if budget - cost >= 0:
                selected.append(msg)
                budget -= cost
            else:
                break

        kept.extend(reversed(selected))
        return Conversation(messages=kept)

    # ── Serialisation ─────────────────────────────────────────────────

    def to_openai_format(self) -> list[dict[str, object]]:
        """Serialise to the OpenAI Chat Completions message list format.

        Returns:
            List of dicts with ``role`` and ``content`` keys, plus
            ``tool_calls`` or ``tool_call_id`` when applicable.
        """
        result: list[dict[str, object]] = []
        for msg in self.messages:
            entry: dict[str, object] = {
                "role": msg.role.value,
                "content": msg.content,
            }
            if msg.name is not None:
                entry["name"] = msg.name
            if msg.tool_calls:
                entry["tool_calls"] = [
                    {
                        "id": tc.call_id,
                        "type": "function",
                        "function": {
                            "name": tc.function_name,
                            "arguments": tc.arguments_json,
                        },
                    }
                    for tc in msg.tool_calls
                ]
            if msg.tool_call_id is not None:
                entry["tool_call_id"] = msg.tool_call_id
            result.append(entry)
        return result

    def to_anthropic_format(self) -> tuple[str, list[dict[str, object]]]:
        """Serialise to the Anthropic Messages API format.

        Anthropic separates the system prompt from the message list.

        Returns:
            Tuple of (system_prompt, messages_list).
        """
        system_parts: list[str] = []
        messages: list[dict[str, object]] = []

        for msg in self.messages:
            if msg.role == MessageRole.SYSTEM:
                system_parts.append(msg.content)
                continue

            role = "user" if msg.role == MessageRole.USER else "assistant"
            if msg.role == MessageRole.TOOL:
                role = "user"

            content: object
            if msg.role == MessageRole.TOOL:
                content = [
                    {
                        "type": "tool_result",
                        "tool_use_id": msg.tool_call_id,
                        "content": msg.content,
                    }
                ]
            elif msg.tool_calls:
                blocks: list[dict[str, object]] = []
                if msg.content:
                    blocks.append({"type": "text", "text": msg.content})
                for tc in msg.tool_calls:
                    blocks.append(
                        {
                            "type": "tool_use",
                            "id": tc.call_id,
                            "name": tc.function_name,
                            "input": tc.arguments_json,
                        }
                    )
                content = blocks
            else:
                content = msg.content

            messages.append({"role": role, "content": content})

        return "\n".join(system_parts), messages

    # ── Dunder ────────────────────────────────────────────────────────

    def __len__(self) -> int:
        return len(self.messages)
