"""Thinking-block parsing, delivery parity and echo on the Anthropic path.

The contract under test: a ``ThinkingBlock`` in an Anthropic-compatible
response reaches the shared ``send_llm_thoughts`` seam and the ``THINK`` log
exactly like ``reasoning_content`` does on the OpenAI-compatible path, while
``thoughts_part`` (the first ``TextBlock``) stays the input to terminal-call
planning and to the wire rebuild, and redacted thinking is echoed back into
the tool loop without ever being logged.
"""

import json
from collections.abc import Iterator
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import AsyncMock, Mock, patch

import pytest
from anthropic.types import (
    ContentBlock,
    MessageParam,
    RedactedThinkingBlock,
    TextBlock,
    ThinkingBlock,
    ToolUseBlock,
    Usage,
)
from anthropic.types import Message as AnthropicMessage
from loguru import logger

import chibi.services.providers.tools  # noqa: F401  (side effect: primes chibi.config)
from chibi.config import gpt_settings
from chibi.constants import TOOL_RESPONSE_WAKE_DESC
from chibi.interfaces.interface import UserInterface
from chibi.models import Message, User
from chibi.services.providers.anthropic import Anthropic
from chibi.services.providers.provider import GeneratedContent
from chibi.services.providers.tools.schemas import ToolResponseSchema

TEST_TOKEN = "test-token-for-anthropic-thinking"
TEST_MODEL = "MiniMax-M3"
WORK_TOOL = "get_current_datetime"


def _response(*blocks: ContentBlock) -> AnthropicMessage:
    """Build an Anthropic assistant response carrying the given blocks.

    Args:
        *blocks: The content blocks of the response.

    Returns:
        The response message the mocked generation returns.
    """
    stop_reason = "tool_use" if any(isinstance(block, ToolUseBlock) for block in blocks) else "end_turn"
    return AnthropicMessage(
        id="msg_1",
        role="assistant",
        model=TEST_MODEL,
        content=list(blocks),
        stop_reason=stop_reason,
        type="message",
        usage=Usage(input_tokens=1, output_tokens=1),
    )


def _interface(*, captures: bool = False, streaming: bool = False) -> tuple[UserInterface, AsyncMock]:
    """Build an interface stub with a recorded thoughts channel.

    Args:
        captures: Whether the interface declares ``captures_llm_thoughts``.
        streaming: Whether the interface opts into live delta streaming.

    Returns:
        The stub interface and the AsyncMock backing its thoughts channel.
    """
    thoughts_channel = AsyncMock()
    stub = SimpleNamespace(
        thread_id=1,
        streaming_enabled=streaming,
        delta_emitted=False,
        captures_llm_thoughts=captures,
        send_llm_thoughts=thoughts_channel,
        send_delta=AsyncMock(),
    )
    return cast("UserInterface", stub), thoughts_channel


async def _run_turn(
    responses: list[AnthropicMessage],
    interface: UserInterface | None,
    conversation: list[Message] | None = None,
    input_text: str = "Hi",
) -> list[MessageParam]:
    """Drive one Anthropic turn through the shared loop with canned responses.

    Args:
        responses: The canned generations, consumed one per loop iteration.
        interface: The request interface, or None.
        conversation: Optional persistence mirror for the turn.
        input_text: The user text placed on the wire.

    Returns:
        The wire message list the turn produced.
    """
    provider = Anthropic(token=TEST_TOKEN)
    generate_mock = AsyncMock(
        side_effect=[GeneratedContent(message=message, forced_tool_choice_sent=False) for message in responses]
    )
    with (
        patch("chibi.services.providers.provider.prepare_system_prompt", new=AsyncMock(return_value="sp")),
        patch.object(Anthropic, "_generate_content", generate_mock),
        patch.object(
            Anthropic,
            "call_functions",
            new=AsyncMock(return_value=[ToolResponseSchema(tool_name=WORK_TOOL, status="ok", result="done")]),
        ),
    ):
        _, wire = await provider._get_chat_completion_response(
            messages=[{"role": "user", "content": [{"type": "text", "text": input_text}]}],
            model=TEST_MODEL,
            user=User(id=1),
            caller_storage_id=1,
            caller_thread_id=0,
            system_prompt="",
            interface=interface,
            conversation_messages=conversation,
        )
    return wire


class _FakeStream:
    """A stream stub: no events at all, one canned final message."""

    def __init__(self, final: AnthropicMessage) -> None:
        """Store the canned final message.

        Args:
            final: The message ``get_final_message`` resolves to.
        """
        self._final = final

    async def __aenter__(self) -> "_FakeStream":
        """Enter the stream context.

        Returns:
            The stream instance itself.
        """
        return self

    async def __aexit__(self, *exc: object) -> None:
        """Leave the stream context."""

    def __aiter__(self) -> "_FakeStream":
        """Return the empty event iterator.

        Returns:
            The stream instance itself.
        """
        return self

    async def __anext__(self) -> object:
        """Produce the next stream event.

        Raises:
            StopAsyncIteration: Always; the stub carries no events.
        """
        raise StopAsyncIteration

    async def get_final_message(self) -> AnthropicMessage:
        """Return the canned final message.

        Returns:
            The message the stream aggregates to.
        """
        return self._final


@pytest.fixture
def think_logs() -> Iterator[list[str]]:
    """Collect the THINK lines emitted while the test runs.

    Yields:
        The captured THINK log lines.
    """
    lines: list[str] = []
    handler_id = logger.add(
        lambda message: lines.append(str(message).rstrip("\n")),
        level="INFO",
        format="{level}:{message}",
    )
    try:
        yield lines
    finally:
        logger.remove(handler_id)


def _think_lines(captured: list[str]) -> list[str]:
    """Pick the THINK entries out of the captured log lines.

    Args:
        captured: All lines captured by the ``think_logs`` fixture.

    Returns:
        The captured THINK lines.
    """
    return [line for line in captured if line.startswith("THINK:")]


class TestToolBranchThinking:
    """The tool branch: precedence, delivery parity and the THINK format."""

    async def test_thinking_block_text_wins_over_the_first_text_block(self, think_logs: list[str]) -> None:
        """The ThinkingBlock text is delivered and logged, not the TextBlock one."""
        interface, _ = _interface()
        thinking = "Considering the tool options"

        with patch("chibi.services.providers.provider.send_llm_thoughts", new_callable=AsyncMock) as send_mock:
            await _run_turn(
                [
                    _response(
                        ThinkingBlock(type="thinking", thinking=thinking, signature="sig_1"),
                        TextBlock(type="text", text="first text block"),
                        ToolUseBlock(type="tool_use", id="toolu_1", name=WORK_TOOL, input={}),
                    ),
                    _response(TextBlock(type="text", text="final answer")),
                ],
                interface,
            )

        send_mock.assert_awaited_once_with(thoughts=thinking, interface=interface)
        lines = _think_lines(think_logs)
        assert len(lines) == 1
        assert f"{TEST_MODEL}: {thinking}." in lines[0]

    async def test_default_off_path_still_logs_the_text_block(self, think_logs: list[str]) -> None:
        """Without a ThinkingBlock the behaviour is unchanged: TextBlock text."""
        interface, _ = _interface()

        with patch("chibi.services.providers.provider.send_llm_thoughts", new_callable=AsyncMock) as send_mock:
            await _run_turn(
                [
                    _response(
                        TextBlock(type="text", text="working on it"),
                        ToolUseBlock(type="tool_use", id="toolu_1", name=WORK_TOOL, input={}),
                    ),
                    _response(TextBlock(type="text", text="final answer")),
                ],
                interface,
            )

        send_mock.assert_awaited_once_with(thoughts="working on it", interface=interface)
        lines = _think_lines(think_logs)
        assert len(lines) == 1
        assert f"{TEST_MODEL}: working on it." in lines[0]

    async def test_thinking_only_response_is_delivered_too(self, think_logs: list[str]) -> None:
        """A response without any TextBlock still delivers its thinking text."""
        interface, _ = _interface()
        thinking = "Thinking with no visible prose"

        with patch("chibi.services.providers.provider.send_llm_thoughts", new_callable=AsyncMock) as send_mock:
            await _run_turn(
                [
                    _response(
                        ThinkingBlock(type="thinking", thinking=thinking, signature="sig_2"),
                        ToolUseBlock(type="tool_use", id="toolu_1", name=WORK_TOOL, input={}),
                    ),
                    _response(TextBlock(type="text", text="final answer")),
                ],
                interface,
            )

        send_mock.assert_awaited_once_with(thoughts=thinking, interface=interface)
        lines = _think_lines(think_logs)
        assert len(lines) == 1
        assert f"{TEST_MODEL}: {thinking}." in lines[0]

    async def test_response_without_any_thoughts_logs_the_fallback(self, think_logs: list[str]) -> None:
        """Neither thinking nor prose keeps today's 'No thoughts' THINK line."""
        interface, _ = _interface()

        with patch("chibi.services.providers.provider.send_llm_thoughts", new_callable=AsyncMock) as send_mock:
            await _run_turn(
                [
                    _response(ToolUseBlock(type="tool_use", id="toolu_1", name=WORK_TOOL, input={})),
                    _response(TextBlock(type="text", text="final answer")),
                ],
                interface,
            )

        send_mock.assert_not_awaited()
        lines = _think_lines(think_logs)
        assert len(lines) == 1
        assert f"{TEST_MODEL}: No thoughts." in lines[0]


class TestNoToolBranchThinking:
    """The no-tool branch: send and log only when thinking exists."""

    async def test_thinking_block_is_delivered_and_logged(self, think_logs: list[str]) -> None:
        """The thinking text reaches the seam and the log verbatim."""
        interface, _ = _interface()
        thinking = "Settling on the final answer"

        with patch("chibi.services.providers.provider.send_llm_thoughts", new_callable=AsyncMock) as send_mock:
            await _run_turn(
                [
                    _response(
                        ThinkingBlock(type="thinking", thinking=thinking, signature="sig_3"),
                        TextBlock(type="text", text="the answer"),
                    )
                ],
                interface,
            )

        send_mock.assert_awaited_once_with(thoughts=thinking, interface=interface)
        assert _think_lines(think_logs) == [f"THINK:{thinking}"]

    async def test_plain_answer_logs_no_think_line(self, think_logs: list[str]) -> None:
        """Without a ThinkingBlock the no-tool branch stays silent."""
        interface, _ = _interface()

        with patch("chibi.services.providers.provider.send_llm_thoughts", new_callable=AsyncMock) as send_mock:
            await _run_turn([_response(TextBlock(type="text", text="plain answer"))], interface)

        send_mock.assert_not_awaited()
        assert _think_lines(think_logs) == []

    async def test_redacted_thinking_is_neither_logged_nor_delivered(self, think_logs: list[str]) -> None:
        """A RedactedThinkingBlock carries no visible text: echoed, never logged."""
        interface, _ = _interface()

        with patch("chibi.services.providers.provider.send_llm_thoughts", new_callable=AsyncMock) as send_mock:
            wire = await _run_turn(
                [
                    _response(
                        RedactedThinkingBlock(type="redacted_thinking", data="encrypted-blob"),
                        TextBlock(type="text", text="plain answer"),
                    )
                ],
                interface,
            )

        send_mock.assert_not_awaited()
        assert _think_lines(think_logs) == []
        assistant = next(message for message in wire if message["role"] == "assistant")
        content = cast("list[dict[str, object]]", assistant["content"])
        assert {"data": "encrypted-blob", "type": "redacted_thinking"} in content


class TestDeliveryGating:
    """The shared send_llm_thoughts seam keeps today's gating."""

    async def test_toggle_off_and_captures_off_delivers_nothing(self, think_logs: list[str]) -> None:
        """Both gates closed: the interface channel stays untouched."""
        interface, thoughts_channel = _interface()

        with patch.object(gpt_settings, "show_llm_thoughts", False):
            await _run_turn(
                [
                    _response(
                        ThinkingBlock(type="thinking", thinking="secret", signature="sig_4"),
                        TextBlock(type="text", text="answer"),
                    )
                ],
                interface,
            )

        thoughts_channel.assert_not_awaited()
        assert _think_lines(think_logs) != []

    async def test_captures_on_delivers_even_with_the_toggle_off(self) -> None:
        """A capturing interface always receives the thinking text."""
        interface, thoughts_channel = _interface(captures=True)

        with patch.object(gpt_settings, "show_llm_thoughts", False):
            await _run_turn(
                [
                    _response(
                        ThinkingBlock(type="thinking", thinking="secret", signature="sig_5"),
                        TextBlock(type="text", text="answer"),
                    )
                ],
                interface,
            )

        thoughts_channel.assert_awaited_once_with("secret")

    async def test_toggle_on_delivers_to_a_plain_interface(self) -> None:
        """The global toggle forwards the thinking text as chat content."""
        interface, thoughts_channel = _interface()

        with patch.object(gpt_settings, "show_llm_thoughts", True):
            await _run_turn(
                [
                    _response(
                        ThinkingBlock(type="thinking", thinking="secret", signature="sig_6"),
                        TextBlock(type="text", text="answer"),
                    )
                ],
                interface,
            )

        thoughts_channel.assert_awaited_once_with("secret")


class TestToolLoopEcho:
    """The follow-up assistant message keeps the thinking blocks and signatures."""

    async def test_thinking_blocks_come_first_and_keep_their_signature(self, think_logs: list[str]) -> None:
        """Anthropic needs thinking, then text, then tool_use, signature intact."""
        interface, _ = _interface()
        thinking = "Deciding which tool to call"

        wire = await _run_turn(
            [
                _response(
                    ThinkingBlock(type="thinking", thinking=thinking, signature="sig_echo"),
                    TextBlock(type="text", text="calling a tool"),
                    ToolUseBlock(type="tool_use", id="toolu_1", name=WORK_TOOL, input={}),
                ),
                _response(TextBlock(type="text", text="final answer")),
            ],
            interface,
        )

        follow_up = next(
            message
            for message in wire
            if message["role"] == "assistant"
            and isinstance(message["content"], list)
            and any(isinstance(block, dict) and block.get("type") == "tool_use" for block in message["content"])
        )
        content = cast("list[dict[str, object]]", follow_up["content"])
        assert content[0] == {"type": "thinking", "thinking": thinking, "signature": "sig_echo"}
        assert content[1].get("type") == "text"
        assert content[2].get("type") == "tool_use"

    async def test_redacted_block_is_echoed_but_never_logged(self, think_logs: list[str]) -> None:
        """The encrypted block travels back; the log carries the TextBlock only."""
        interface, _ = _interface()

        wire = await _run_turn(
            [
                _response(
                    RedactedThinkingBlock(type="redacted_thinking", data="encrypted-blob"),
                    TextBlock(type="text", text="working on it"),
                    ToolUseBlock(type="tool_use", id="toolu_1", name=WORK_TOOL, input={}),
                ),
                _response(TextBlock(type="text", text="final answer")),
            ],
            interface,
        )

        lines = _think_lines(think_logs)
        assert len(lines) == 1
        assert "working on it" in lines[0]
        assert "encrypted-blob" not in lines[0]
        follow_up = next(
            message
            for message in wire
            if message["role"] == "assistant"
            and isinstance(message["content"], list)
            and any(isinstance(block, dict) and block.get("type") == "tool_use" for block in message["content"])
        )
        content = cast("list[dict[str, object]]", follow_up["content"])
        assert content[0] == {"type": "redacted_thinking", "data": "encrypted-blob"}
        assert content[1].get("type") == "text"
        assert content[2].get("type") == "tool_use"


class TestTerminalTurnInputs:
    """thoughts_part, not thinking text, feeds the terminal-call planning."""

    async def test_hidden_ack_message_carries_the_text_block_only(self, think_logs: list[str]) -> None:
        """The persisted hidden ack holds the CoT text, never the thinking text."""
        wake = json.dumps(
            {
                "type": "tool response",
                "desc": TOOL_RESPONSE_WAKE_DESC,
                "tool_name": "delegate_task",
                "tool_response": {"tool_name": "delegate_task", "status": "ok", "result": {}},
                "datetime_now": "2026-10-20 12:00:00 UTC+0000",
            }
        )
        conversation = [
            Message(role="user", content=wake),
            Message(role="assistant", content="The substantive answer", visibility="visible"),
            Message(role="user", content=wake),
        ]
        interface, _ = _interface()

        await _run_turn(
            [
                _response(
                    ThinkingBlock(type="thinking", thinking="SECRET THOUGHTS", signature="sig_ack"),
                    TextBlock(type="text", text="private CoT"),
                    ToolUseBlock(type="tool_use", id="toolu_ack", name="ack_silently", input={}),
                )
            ],
            interface,
            conversation=conversation,
            input_text=wake,
        )

        hidden = [message for message in conversation if message.role == "assistant" and message.visibility == "hidden"]
        assert len(hidden) == 1
        assert hidden[0].content == "private CoT"
        assert "SECRET THOUGHTS" not in hidden[0].content
        lines = _think_lines(think_logs)
        assert len(lines) == 1
        assert "SECRET THOUGHTS" in lines[0]


class TestStreamThinking:
    """A streamed final message carrying a ThinkingBlock behaves like the plain path."""

    async def test_stream_final_message_thinking_is_delivered_and_logged(self, think_logs: list[str]) -> None:
        """The aggregated stream message goes through the same seam and log."""
        interface, thoughts_channel = _interface(captures=True, streaming=True)
        thinking = "Streamed reasoning"
        provider = Anthropic(token=TEST_TOKEN)
        final = _response(
            ThinkingBlock(type="thinking", thinking=thinking, signature="sig_stream"),
            TextBlock(type="text", text="streamed answer"),
        )
        mock_client: Any = SimpleNamespace(
            messages=SimpleNamespace(stream=Mock(return_value=_FakeStream(final)), create=AsyncMock())
        )
        provider._client = mock_client

        with patch("chibi.services.providers.provider.prepare_system_prompt", new=AsyncMock(return_value="sp")):
            await provider._get_chat_completion_response(
                messages=[{"role": "user", "content": [{"type": "text", "text": "Hi"}]}],
                model=TEST_MODEL,
                user=User(id=1),
                caller_storage_id=1,
                caller_thread_id=0,
                system_prompt="",
                interface=interface,
            )

        thoughts_channel.assert_awaited_once_with(thinking)
        assert _think_lines(think_logs) == [f"THINK:{thinking}"]
