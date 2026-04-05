"""Tests for SSE protocol parser and stream assembler."""

from src.semester_1.module_01_transformers.week_4_apis.streaming import (
    StreamAssembler,
    parse_sse_stream,
)


class TestParseSSEStream:
    """Tests for the SSE parser."""

    def test_single_data_event(self) -> None:
        raw = "data: hello\n\n"
        events = parse_sse_stream(raw)
        assert len(events) == 1
        assert events[0].data == "hello"
        assert events[0].event == "message"

    def test_multiple_events(self) -> None:
        raw = "data: first\n\ndata: second\n\n"
        events = parse_sse_stream(raw)
        assert len(events) == 2
        assert events[0].data == "first"
        assert events[1].data == "second"

    def test_multiline_data(self) -> None:
        raw = "data: line1\ndata: line2\n\n"
        events = parse_sse_stream(raw)
        assert len(events) == 1
        assert events[0].data == "line1\nline2"

    def test_event_type_field(self) -> None:
        raw = "event: custom\ndata: payload\n\n"
        events = parse_sse_stream(raw)
        assert events[0].event == "custom"

    def test_id_field(self) -> None:
        raw = "id: 42\ndata: payload\n\n"
        events = parse_sse_stream(raw)
        assert events[0].event_id == "42"

    def test_retry_field(self) -> None:
        raw = "retry: 5000\ndata: payload\n\n"
        events = parse_sse_stream(raw)
        assert events[0].retry == 5000

    def test_retry_non_integer_ignored(self) -> None:
        raw = "retry: abc\ndata: payload\n\n"
        events = parse_sse_stream(raw)
        assert events[0].retry is None

    def test_comments_ignored(self) -> None:
        raw = ": this is a comment\ndata: actual\n\n"
        events = parse_sse_stream(raw)
        assert len(events) == 1
        assert events[0].data == "actual"

    def test_leading_space_stripped(self) -> None:
        raw = "data: hello\n\n"
        events = parse_sse_stream(raw)
        assert events[0].data == "hello"

    def test_empty_data_lines_skipped(self) -> None:
        raw = "\n\n"
        events = parse_sse_stream(raw)
        assert len(events) == 0

    def test_no_trailing_blank_line(self) -> None:
        raw = "data: unterminated"
        events = parse_sse_stream(raw)
        assert len(events) == 1
        assert events[0].data == "unterminated"

    def test_openai_style_stream(self) -> None:
        raw = (
            'data: {"choices":[{"delta":{"content":"Hi"}}]}\n\n'
            'data: {"choices":[{"delta":{"content":"!"}}]}\n\n'
            "data: [DONE]\n\n"
        )
        events = parse_sse_stream(raw)
        assert len(events) == 3
        assert events[2].data == "[DONE]"

    def test_anthropic_style_events(self) -> None:
        raw = (
            'event: message_start\ndata: {"type":"message_start"}\n\n'
            'event: content_block_delta\ndata: {"delta":{"text":"Hi"}}\n\n'
            "event: message_stop\ndata: {}\n\n"
        )
        events = parse_sse_stream(raw)
        assert len(events) == 3
        assert events[0].event == "message_start"
        assert events[2].event == "message_stop"

    def test_field_without_colon(self) -> None:
        raw = "data\n\n"
        events = parse_sse_stream(raw)
        assert len(events) == 1
        assert events[0].data == ""


class TestStreamAssembler:
    """Tests for the streaming delta assembler."""

    def test_text_concatenation(self) -> None:
        asm = StreamAssembler()
        asm.feed(content="Hello")
        asm.feed(content=" ")
        asm.feed(content="world")
        assert asm.text == "Hello world"

    def test_finish_reason(self) -> None:
        asm = StreamAssembler()
        asm.feed(content="done")
        asm.feed(finish_reason="stop")
        assert asm.is_complete
        assert asm.finish_reason == "stop"

    def test_not_complete_initially(self) -> None:
        asm = StreamAssembler()
        assert not asm.is_complete

    def test_tool_call_assembly(self) -> None:
        asm = StreamAssembler()
        asm.feed(tool_call_index=0, tool_call_id="tc-1", tool_function_name="search")
        asm.feed(tool_call_index=0, tool_function_args='{"q":')
        asm.feed(tool_call_index=0, tool_function_args='"test"}')
        calls = asm.assembled_tool_calls
        assert len(calls) == 1
        assert calls[0]["id"] == "tc-1"
        assert calls[0]["name"] == "search"
        assert calls[0]["arguments"] == '{"q":"test"}'

    def test_multiple_tool_calls(self) -> None:
        asm = StreamAssembler()
        asm.feed(tool_call_index=0, tool_call_id="tc-1", tool_function_name="fn_a")
        asm.feed(tool_call_index=1, tool_call_id="tc-2", tool_function_name="fn_b")
        calls = asm.assembled_tool_calls
        assert len(calls) == 2
        assert calls[0]["name"] == "fn_a"
        assert calls[1]["name"] == "fn_b"

    def test_empty_content_ignored(self) -> None:
        asm = StreamAssembler()
        asm.feed(content="")
        asm.feed(content="a")
        assert asm.text == "a"
