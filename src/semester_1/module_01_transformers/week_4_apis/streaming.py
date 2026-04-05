"""Server-Sent Events (SSE) protocol parser and stream assembly.

Implements the SSE framing protocol used by OpenAI, Anthropic, and other
LLM providers for token-level streaming.

SSE Wire Format (W3C Specification)
------------------------------------
The server sends a stream of UTF-8 text where events are separated by
blank lines.  Each event consists of one or more fields::

    event: <event_type>
    data: <payload>
    id: <event_id>
    retry: <reconnect_ms>

    (blank line terminates the event)

Multiple ``data:`` lines are concatenated with ``\\n``.  Lines beginning
with ``:`` are comments and must be ignored.  Fields without a ``:``
use the whole line as the field name with an empty value.

For LLM streaming, the typical pattern is::

    data: {"choices":[{"delta":{"content":"Hello"}}]}

    data: {"choices":[{"delta":{"content":" world"}}]}

    data: [DONE]

Stream Assembly
---------------
Streaming deltas are assembled into a complete response by concatenating
``content`` fields.  Tool-call arguments may arrive across multiple
deltas and must be buffered by ``tool_call_index``.

References
----------
- W3C Server-Sent Events specification
- OpenAI Streaming guide (2025)
- Anthropic Streaming Messages documentation (2025)
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass, field

# ---------------------------------------------------------------------------
# SSE event
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SSEEvent:
    """A single parsed SSE event.

    Attributes:
        event: Event type (default ``"message"``).
        data: Concatenated data payload.
        event_id: Optional event ID.
        retry: Optional reconnect interval in milliseconds.
    """

    event: str = "message"
    data: str = ""
    event_id: str | None = None
    retry: int | None = None


# ---------------------------------------------------------------------------
# SSE parser
# ---------------------------------------------------------------------------


def parse_sse_stream(raw: str) -> list[SSEEvent]:
    """Parse a raw SSE text stream into discrete events.

    Implements the W3C SSE parsing algorithm:

    1. Split input into lines.
    2. Accumulate fields until a blank line signals end-of-event.
    3. Yield the event and reset the accumulator.

    Args:
        raw: Raw SSE text (may contain multiple events).

    Returns:
        List of parsed events (comments stripped, empty events dropped).
    """
    events: list[SSEEvent] = []
    # Accumulator state
    event_type: str = "message"
    data_lines: list[str] = []
    event_id: str | None = None
    retry: int | None = None

    for line in raw.splitlines():
        # Blank line → dispatch event
        if not line:
            if data_lines:
                events.append(
                    SSEEvent(
                        event=event_type,
                        data="\n".join(data_lines),
                        event_id=event_id,
                        retry=retry,
                    )
                )
            # Reset
            event_type = "message"
            data_lines = []
            event_id = None
            retry = None
            continue

        # Comments
        if line.startswith(":"):
            continue

        # Field parsing
        if ":" in line:
            field_name, _, field_value = line.partition(":")
            # Strip single leading space from value (per spec)
            if field_value.startswith(" "):
                field_value = field_value[1:]
        else:
            field_name = line
            field_value = ""

        if field_name == "data":
            data_lines.append(field_value)
        elif field_name == "event":
            event_type = field_value
        elif field_name == "id":
            event_id = field_value
        elif field_name == "retry":
            with contextlib.suppress(ValueError):
                retry = int(field_value)

    # Final event if stream didn't end with blank line
    if data_lines:
        events.append(
            SSEEvent(
                event=event_type,
                data="\n".join(data_lines),
                event_id=event_id,
                retry=retry,
            )
        )

    return events


# ---------------------------------------------------------------------------
# Stream assembler
# ---------------------------------------------------------------------------


@dataclass
class StreamAssembler:
    """Assembles streaming deltas into a complete response.

    Concatenates text content and buffers tool-call argument fragments
    by index.

    Usage::

        asm = StreamAssembler()
        for delta in streaming_response:
            asm.feed(content=delta.content, ...)
        print(asm.text)
    """

    text: str = ""
    tool_calls: dict[int, dict[str, str]] = field(default_factory=dict)
    finish_reason: str | None = None

    def feed(
        self,
        *,
        content: str = "",
        finish_reason: str | None = None,
        tool_call_index: int | None = None,
        tool_call_id: str | None = None,
        tool_function_name: str | None = None,
        tool_function_args: str | None = None,
    ) -> None:
        """Incorporate a single streaming delta.

        Args:
            content: Text content fragment.
            finish_reason: Reason the stream ended.
            tool_call_index: Index of the tool call being built.
            tool_call_id: ID of the tool call.
            tool_function_name: Function name.
            tool_function_args: Argument fragment (appended).
        """
        if content:
            self.text += content
        if finish_reason is not None:
            self.finish_reason = finish_reason
        if tool_call_index is not None:
            if tool_call_index not in self.tool_calls:
                self.tool_calls[tool_call_index] = {
                    "id": "",
                    "name": "",
                    "arguments": "",
                }
            tc = self.tool_calls[tool_call_index]
            if tool_call_id:
                tc["id"] = tool_call_id
            if tool_function_name:
                tc["name"] = tool_function_name
            if tool_function_args:
                tc["arguments"] += tool_function_args

    @property
    def is_complete(self) -> bool:
        """True if a finish reason has been received."""
        return self.finish_reason is not None

    @property
    def assembled_tool_calls(self) -> list[dict[str, str]]:
        """Return tool calls sorted by index."""
        return [self.tool_calls[i] for i in sorted(self.tool_calls)]
