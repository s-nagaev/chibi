"""LLM thoughts parity in the scheduler interfaces.

Covers the Telegram SchedulerInterface (tg-thinking drafts) and the
StdioSchedulerInterface (reasoning buffered for the answer frame, never
sent as plain text).
"""

from typing import Any
from unittest.mock import AsyncMock, call

import pytest

import chibi.interfaces.scheduler_interface as scheduler_interface_module
from chibi.interfaces.interface import UserInterface
from chibi.interfaces.scheduler_interface import SchedulerInterface, StdioSchedulerInterface

pytestmark = pytest.mark.asyncio


@pytest.fixture(autouse=True)
def _reset_scheduler_bot_singleton():
    """Reset the shared scheduler Bot singleton around every test."""
    scheduler_interface_module._scheduler_bot = None
    yield
    scheduler_interface_module._scheduler_bot = None


@pytest.fixture
def scheduler_bot() -> AsyncMock:
    """Install an AsyncMock as the shared scheduler Bot for the duration of a test."""
    bot = AsyncMock()
    scheduler_interface_module._scheduler_bot = bot
    return bot


@pytest.fixture
def interface() -> SchedulerInterface:
    """A scheduler interface bound to a non-threaded chat."""
    return SchedulerInterface(user_id=1, storage_id=1, chat_id=555, thread_id=0)


def _draft_calls(bot: AsyncMock) -> list:
    """Return all ``do_api_request`` calls recorded on the mocked bot."""
    return [c for c in bot.mock_calls if c[0] == "do_api_request"]


class TestSendLlmThoughts:
    """send_llm_thoughts delivers an ephemeral tg-thinking draft via the scheduler bot."""

    async def test_sends_thinking_draft(self, interface, scheduler_bot) -> None:
        """The draft is sent with chat_id and a non-zero draft_id; no thread key for thread 0."""
        await interface.send_llm_thoughts("reasoning about the task")

        calls = _draft_calls(scheduler_bot)
        assert len(calls) == 1
        args, kwargs = calls[0][1], calls[0][2]
        assert args[0] == "sendRichMessageDraft"
        payload = kwargs["api_kwargs"]
        assert payload["chat_id"] == 555
        assert payload["draft_id"] == interface._thinking_draft_id
        assert payload["draft_id"] != 0
        assert payload["rich_message"]["blocks"] == [{"type": "thinking", "text": "reasoning about the task"}]
        # thread_id=0 must not produce a message_thread_id key
        assert "message_thread_id" not in payload

    async def test_uses_thread_id_when_set(self, scheduler_bot) -> None:
        """Non-zero thread ids are forwarded as message_thread_id."""
        interface = SchedulerInterface(user_id=1, storage_id=1, chat_id=555, thread_id=42)

        await interface.send_llm_thoughts("reasoning")

        payload = _draft_calls(scheduler_bot)[0][2]["api_kwargs"]
        assert payload["message_thread_id"] == 42

    async def test_draft_id_is_stable_across_calls(self, interface, scheduler_bot) -> None:
        """Consecutive thought updates reuse the same draft_id."""
        await interface.send_llm_thoughts("first chunk")
        await interface.send_llm_thoughts("second chunk")

        calls = _draft_calls(scheduler_bot)
        assert len(calls) == 2
        first_id = calls[0][2]["api_kwargs"]["draft_id"]
        second_id = calls[1][2]["api_kwargs"]["draft_id"]
        assert first_id == second_id == interface._thinking_draft_id

    @pytest.mark.parametrize("thoughts", ["", "No content"])
    async def test_empty_thoughts_send_nothing(self, interface, scheduler_bot, thoughts) -> None:
        """Empty thoughts and the 'No content' sentinel never hit the bot."""
        await interface.send_llm_thoughts(thoughts)

        scheduler_bot.do_api_request.assert_not_awaited()

    async def test_send_failure_is_swallowed_and_draft_id_reset(self, interface, scheduler_bot) -> None:
        """A failing draft send must not raise and must reset the draft id."""
        scheduler_bot.do_api_request.side_effect = RuntimeError("telegram down")

        await interface.send_llm_thoughts("reasoning")  # must not raise

        assert interface._thinking_draft_id is None

    async def test_no_plain_text_fallback(self, interface, scheduler_bot) -> None:
        """Thoughts are never delivered as a plain text message on failure."""
        scheduler_bot.do_api_request.side_effect = RuntimeError("telegram down")

        await interface.send_llm_thoughts("reasoning")

        scheduler_bot.send_message.assert_not_awaited()


class TestClearThinkingDraft:
    """The draft is cleared before the final message and always reset."""

    async def test_send_message_clears_draft_before_final_message(self, interface, scheduler_bot) -> None:
        """The clear payload (zero-width space) precedes the final text message."""
        await interface.send_llm_thoughts("reasoning")
        draft_id = interface._thinking_draft_id

        await interface.send_message("final answer")

        calls = _draft_calls(scheduler_bot)
        assert len(calls) == 2
        clear_payload = calls[1][2]["api_kwargs"]
        assert clear_payload["draft_id"] == draft_id
        assert clear_payload["rich_message"]["blocks"] == [{"type": "thinking", "text": "\u200b"}]
        assert interface._thinking_draft_id is None
        # The clear draft call must precede the final send_message call.
        send_index = [c[0] for c in scheduler_bot.mock_calls].index("send_message")
        clear_index = [c[0] for c in scheduler_bot.mock_calls].index("do_api_request", 1)
        assert clear_index < send_index

    async def test_send_message_without_draft_makes_no_extra_api_call(self, interface, scheduler_bot) -> None:
        """send_message alone never calls do_api_request."""
        await interface.send_message("just a message")

        scheduler_bot.do_api_request.assert_not_awaited()
        scheduler_bot.send_message.assert_awaited_once()

    async def test_clear_failure_is_swallowed_and_draft_id_reset(self, interface, scheduler_bot) -> None:
        """A failing clear must not raise and must still reset the draft id."""
        await interface.send_llm_thoughts("reasoning")
        scheduler_bot.do_api_request.side_effect = RuntimeError("telegram down")

        await interface.send_message("final answer")  # must not raise

        assert interface._thinking_draft_id is None
        scheduler_bot.send_message.assert_awaited_once()


class TestStdioSchedulerInterfaceThoughts:
    """StdioSchedulerInterface buffers thoughts and attaches them to the answer frame."""

    @pytest.fixture(autouse=True)
    def _clean_emitter_registry(self) -> Any:
        """Reset the module-level stdio delivery emitter around every test."""
        scheduler_interface_module._stdio_delivery_emitter = None
        yield
        scheduler_interface_module._stdio_delivery_emitter = None

    @pytest.fixture
    def emitter(self) -> AsyncMock:
        """Install an AsyncMock as the session delivery emitter."""
        emitter = AsyncMock()
        scheduler_interface_module.set_stdio_delivery_emitter(emitter)
        return emitter

    @pytest.fixture
    def stdio_interface(self) -> StdioSchedulerInterface:
        """A stdio scheduler interface bound to session thread 7."""
        return StdioSchedulerInterface(user_id=-999, storage_id=-999, chat_id=0, thread_id=7)

    def test_no_thinking_draft_machinery(self) -> None:
        """The interface gains no Telegram thinking-draft machinery."""
        assert not hasattr(StdioSchedulerInterface, "_thinking_draft_id")
        assert not hasattr(StdioSchedulerInterface, "_clear_thinking_draft")

    def test_captures_llm_thoughts_flag(self, stdio_interface) -> None:
        """Thoughts reach the interface even when SHOW_LLM_THOUGHTS is off."""
        assert StdioSchedulerInterface.captures_llm_thoughts is True
        assert stdio_interface.captures_llm_thoughts is True

    def test_send_llm_thoughts_is_overridden(self) -> None:
        """The base plain-text fallback must never be inherited."""
        assert StdioSchedulerInterface.send_llm_thoughts is not UserInterface.send_llm_thoughts

    async def test_thoughts_are_buffered_and_attached(self, stdio_interface, emitter) -> None:
        """Thoughts are buffered (never sent plain) and ride the next message frame."""
        await stdio_interface.send_llm_thoughts("reasoning about the task")
        emitter.assert_not_awaited()

        await stdio_interface.send_message("final answer")

        emitter.assert_awaited_once_with(7, "final answer", "reasoning about the task")

    async def test_multiple_chunks_are_joined(self, stdio_interface, emitter) -> None:
        """Consecutive thought chunks accumulate in arrival order."""
        await stdio_interface.send_llm_thoughts("first chunk")
        await stdio_interface.send_llm_thoughts("second chunk")

        await stdio_interface.send_message("answer")

        emitter.assert_awaited_once_with(7, "answer", "first chunk\nsecond chunk")

    async def test_buffer_is_reset_after_send(self, stdio_interface, emitter) -> None:
        """Reasoning rides exactly one message frame, not every later one."""
        await stdio_interface.send_llm_thoughts("reasoning")
        await stdio_interface.send_message("answer one")
        await stdio_interface.send_message("answer two")

        assert emitter.await_args_list[-1] == call(7, "answer two", None)

    @pytest.mark.parametrize("thoughts", ["", "No content"])
    async def test_empty_thoughts_are_ignored(self, stdio_interface, emitter, thoughts) -> None:
        """Empty thoughts and the 'No content' sentinel are not buffered."""
        await stdio_interface.send_llm_thoughts(thoughts)

        assert stdio_interface.response_thoughts is None

        await stdio_interface.send_message("answer")
        emitter.assert_awaited_once_with(7, "answer", None)

    async def test_no_plain_thoughts_message_frame(self, stdio_interface, emitter) -> None:
        """Regression: a scheduled turn with SHOW_LLM_THOUGHTS=true never emits a plain '💡💭' message."""
        await stdio_interface.send_llm_thoughts("private reasoning")
        await stdio_interface.send_message("final answer")

        assert emitter.await_count == 1
        args = emitter.await_args.args
        content = args[1]
        assert "💡💭" not in content
        assert "private reasoning" not in content
        assert args[2] == "private reasoning"

    async def test_message_without_emitter_is_dropped_with_thoughts(self, stdio_interface) -> None:
        """No stdio session: the message and the buffered reasoning are both dropped."""
        await stdio_interface.send_llm_thoughts("reasoning")

        await stdio_interface.send_message("answer")  # must not raise

        assert stdio_interface.response_thoughts is None
