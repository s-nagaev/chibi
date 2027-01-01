"""Tool-call lifecycle event frame coverage for the IDE stdio transport."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import AsyncMock, patch

import pytest
from openai.types.chat import ChatCompletionToolParam
from openai.types.shared_params import FunctionDefinition

import chibi.config  # noqa: F401
from chibi.interfaces.stdio_runner import (
    COMMANDS,
    PROTOCOL_VERSION,
    TOOL_EVENT_ARGS_MAX_CHARS,
    TOOL_EVENT_RESULT_PREVIEW_MAX_CHARS,
    StdioRunner,
)
from chibi.services.events.subagent_events import subagent_tracker
from chibi.services.events.tool_events import tool_event_tracker
from chibi.services.providers.tools.tool import ChibiTool, RegisteredChibiTools
from chibi.services.providers.tools.utils import CallTracker

READY_FRAME: dict[str, Any] = {
    "type": "ready",
    "protocol_version": PROTOCOL_VERSION,
    "server": {"name": "chibi", "version": "1.0.0"},
    "capabilities": {"commands": COMMANDS, "models": True, "media": True},
}

RUNNERS: list[StdioRunner] = []


class EchoTool(ChibiTool):
    """Test-only foreground tool used to exercise the emission path."""

    register = False
    run_in_background_by_default = False
    name = "echo_test"
    definition = ChatCompletionToolParam(
        type="function",
        function=FunctionDefinition(
            name="echo_test",
            description="Echo a value back.",
            parameters={"type": "object", "properties": {}, "required": []},
        ),
    )

    @classmethod
    async def function(cls, **kwargs: Any) -> dict[str, Any]:
        """Echo the ``value`` argument back.

        Args:
            **kwargs: The tool payload.

        Returns:
            The echoed value under the ``echo`` key.
        """
        return {"echo": kwargs.get("value")}


class ErrorTool(ChibiTool):
    """Test-only foreground tool whose function always raises."""

    register = False
    run_in_background_by_default = False
    name = "error_test"
    definition = ChatCompletionToolParam(
        type="function",
        function=FunctionDefinition(
            name="error_test",
            description="Fail.",
            parameters={"type": "object", "properties": {}, "required": []},
        ),
    )

    @classmethod
    async def function(cls, **kwargs: Any) -> dict[str, Any]:
        """Raise a deterministic failure.

        Args:
            **kwargs: The tool payload.

        Raises:
            ValueError: Always raised.
        """
        raise ValueError("boom")


class OutputRecorder:
    """Capture protocol frames written through the locked line writer."""

    def __init__(self) -> None:
        """Initialize empty captured output."""
        self.frames: list[dict[str, Any]] = []

    async def __call__(self, message: dict[str, Any]) -> None:
        """Capture one protocol frame.

        Args:
            message: JSON-compatible protocol frame.
        """
        self.frames.append(message)


def runner() -> tuple[StdioRunner, list[dict[str, Any]]]:
    """Create a runner with captured protocol output.

    The recorder replaces ``_write_line`` so every write path is captured.

    Returns:
        The runner and its mutable captured-frame list.
    """
    instance = StdioRunner()
    recorder = OutputRecorder()
    instance.__dict__["_write_line"] = recorder
    RUNNERS.append(instance)
    return instance, recorder.frames


def initialize(capabilities: Any = None) -> dict[str, Any]:
    """Build an initialize message.

    Args:
        capabilities: Optional client capabilities payload.

    Returns:
        A protocol initialize message.
    """
    message: dict[str, Any] = {"type": "initialize", "protocol_version": PROTOCOL_VERSION}
    if capabilities is not None:
        message["capabilities"] = capabilities
    return message


def tool_events(frames: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return only the tool_event frames from the captured output.

    Args:
        frames: Captured frame list.

    Returns:
        The tool_event frames in wire order.
    """
    return [frame for frame in frames if frame.get("type") == "tool_event"]


def without_tool_call_id(frames: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return frame copies without the minted ``tool_call_id``.

    Args:
        frames: Captured ``tool_event`` frames.

    Returns:
        The frames with the dynamic ``tool_call_id`` key removed.
    """
    return [{key: value for key, value in frame.items() if key != "tool_call_id"} for frame in frames]


def running_tool_events(thread_id: int = 7) -> SimpleNamespace:
    """Build a minimal open interface stand-in for a tool call.

    Args:
        thread_id: The thread id reported by the interface.

    Returns:
        An interface stand-in whose request is still open.
    """
    return SimpleNamespace(thread_id=thread_id, is_closed=False)


@pytest.fixture(autouse=True)
async def tool_event_cleanup() -> Any:
    """Release sinks, settle emissions and reset the call tracker after each test."""
    yield
    tool_event_tracker.set_sink(None)
    subagent_tracker.set_sink(None)
    for instance in RUNNERS:
        await instance.drain_subagent_events()
    RUNNERS.clear()
    CallTracker()._calls.clear()


class TestHandshake:
    """Capability parsing for the tool_events opt-in flag."""

    @pytest.mark.asyncio
    async def test_tool_events_capability_enables_emission(self) -> None:
        """Declaring tool_events enables the session flag and binds the sink."""
        instance, output = runner()

        await instance._handle_message(initialize({"tool_events": True}))

        assert instance._tool_events_enabled is True
        assert tool_event_tracker._sink is instance
        assert output[0] == READY_FRAME

    @pytest.mark.asyncio
    async def test_v1_client_without_capability_never_binds_sink(self) -> None:
        """Clients that never send capabilities get no tool-event sink."""
        instance, output = runner()

        await instance._handle_message(initialize())

        assert instance._tool_events_enabled is False
        assert tool_event_tracker._sink is None
        assert output[0] == READY_FRAME

    @pytest.mark.asyncio
    async def test_malformed_capabilities_do_not_enable_emission(self) -> None:
        """Non-object capabilities payloads keep emission off."""
        instance, output = runner()

        await instance._handle_message(initialize("not-an-object"))

        assert instance._tool_events_enabled is False
        assert tool_event_tracker._sink is None
        assert output[0] == READY_FRAME


class TestActiveRequestMap:
    """The dedicated thread -> request_id map, independent of the subagents gate."""

    @pytest.mark.asyncio
    async def test_begin_request_populates_the_map_without_subagents(self) -> None:
        """begin_request fills the map even when the subagents gate is closed."""
        instance, _output = runner()

        await instance._handle_message(initialize({"tool_events": True}))

        assert instance._subagent_events_enabled is False
        instance.begin_request(7, "r1")

        assert instance._active_requests == {7: "r1"}
        assert instance._subagent_requests == {}

    @pytest.mark.asyncio
    async def test_end_request_retains_the_request_for_post_settle_emission(self) -> None:
        """end_request moves the finished request id into the retained slot."""
        instance, _output = runner()

        await instance._handle_message(initialize({"tool_events": True}))
        instance.begin_request(7, "r1")
        instance.end_request(7, "r1")

        assert instance._active_requests == {}
        assert instance._last_requests == {7: "r1"}

    @pytest.mark.asyncio
    async def test_end_request_keeps_a_newer_owners_entry(self) -> None:
        """A finishing request never evicts a newer request's map entry."""
        instance, _output = runner()

        await instance._handle_message(initialize({"tool_events": True}))
        instance.begin_request(7, "r1")
        instance.begin_request(7, "r2")
        instance.end_request(7, "r1")

        assert instance._active_requests == {7: "r2"}
        assert instance._last_requests == {}

    @pytest.mark.asyncio
    async def test_end_request_of_the_last_request_overwrites_the_slot(self) -> None:
        """A thread's retained slot always points at its latest finished request."""
        instance, _output = runner()

        await instance._handle_message(initialize({"tool_events": True}))
        instance.begin_request(7, "r1")
        instance.end_request(7, "r1")
        instance.begin_request(7, "r2")
        instance.end_request(7, "r2")

        assert instance._last_requests == {7: "r2"}


class TestForegroundEmission:
    """Start/end frames around foreground tool calls."""

    @pytest.mark.asyncio
    async def test_start_and_end_frames_with_shape(self) -> None:
        """A foreground call emits exactly one start and one end frame."""
        instance, output = runner()

        await instance._handle_message(initialize({"tool_events": True}))
        instance.begin_request(7, "r1")

        result = await EchoTool.tool(value="hello", interface=running_tool_events(7))

        assert result.status == "ok"
        frames = tool_events(output)
        assert without_tool_call_id(frames) == [
            {
                "type": "tool_event",
                "request_id": "r1",
                "phase": "start",
                "name": "echo_test",
                "args": {"value": "hello"},
                "subagent_name": None,
                "subagent_id": None,
            },
            {
                "type": "tool_event",
                "request_id": "r1",
                "phase": "end",
                "name": "echo_test",
                "ok": True,
                "result_preview": '{"echo": "hello"}',
                "subagent_name": None,
                "subagent_id": None,
            },
        ]
        assert frames[0]["tool_call_id"]
        assert frames[1]["tool_call_id"] == frames[0]["tool_call_id"]

    @pytest.mark.asyncio
    async def test_emits_when_subagents_disabled(self) -> None:
        """tool_events=true with subagents=false still emits via the dedicated map."""
        instance, output = runner()

        await instance._handle_message(initialize({"tool_events": True, "subagents": False}))
        assert instance._subagent_events_enabled is False
        assert instance._tool_events_enabled is True
        instance.begin_request(7, "r1")

        await EchoTool.tool(value="only-tool-events", interface=running_tool_events(7))

        frames = tool_events(output)
        assert [frame["phase"] for frame in frames] == ["start", "end"]
        assert all(frame["request_id"] == "r1" for frame in frames)

    @pytest.mark.asyncio
    async def test_failed_tool_reports_not_ok(self) -> None:
        """A tool that fails internally emits a paired end frame with ok false."""
        instance, output = runner()

        await instance._handle_message(initialize({"tool_events": True}))
        instance.begin_request(7, "r1")

        result = await ErrorTool.tool(interface=running_tool_events(7))

        assert result.status == "error"
        frames = tool_events(output)
        assert [frame["phase"] for frame in frames] == ["start", "end"]
        assert frames[1]["ok"] is False
        assert frames[1]["result_preview"] == "boom"

    @pytest.mark.asyncio
    async def test_args_cap_replaces_oversized_payload(self) -> None:
        """An oversized args mapping is replaced by the truncation marker."""
        instance, output = runner()

        await instance._handle_message(initialize({"tool_events": True}))
        instance.begin_request(7, "r1")

        await EchoTool.tool(value="x" * (TOOL_EVENT_ARGS_MAX_CHARS * 4), interface=running_tool_events(7))

        start = tool_events(output)[0]
        assert start["args"] == {"_truncated": True}
        assert len(json.dumps(start["args"])) <= TOOL_EVENT_ARGS_MAX_CHARS

    @pytest.mark.asyncio
    async def test_result_preview_is_capped(self) -> None:
        """The result preview never exceeds the wire cap."""
        instance, output = runner()

        await instance._handle_message(initialize({"tool_events": True}))
        instance.begin_request(7, "r1")

        await EchoTool.tool(value="y" * (TOOL_EVENT_RESULT_PREVIEW_MAX_CHARS * 3), interface=running_tool_events(7))

        end = tool_events(output)[1]
        assert len(end["result_preview"]) == TOOL_EVENT_RESULT_PREVIEW_MAX_CHARS


class TestBackgroundEmission:
    """Start/end frames around background tool runs.

    A background run is the only mode a sub-agent delegation realistically
    uses, so the frames it emits are what makes the delegation call visible
    in the desktop UI at all. The start frame is written at dispatch time,
    while the parent request is still active; the end frame is written by
    the spawned task whenever it finishes, even if the parent request has
    settled in the meantime (the retained last-request slot keeps the id
    resolvable).
    """

    @staticmethod
    def capture_coro(captured: list[Any]) -> Any:
        """Build a ``run_task`` stand-in that collects the spawned coroutine.

        Args:
            captured: List the spawned coroutines are appended to.

        Returns:
            A synchronous ``run_task`` replacement.
        """

        def run_task(coro: Any, **kwargs: Any) -> None:
            captured.append(coro)

        return run_task

    @pytest.mark.asyncio
    async def test_background_run_emits_start_at_dispatch_and_end_on_completion(self) -> None:
        """A background run emits one start frame and one end frame."""
        instance, output = runner()

        await instance._handle_message(initialize({"tool_events": True}))
        instance.begin_request(7, "r1")

        captured: list[Any] = []
        with (
            patch(
                "chibi.services.providers.tools.tool.task_manager.run_task",
                side_effect=self.capture_coro(captured),
            ),
            patch("chibi.services.bot.handle_tool_response", new=AsyncMock(return_value=None)),
        ):
            result = await EchoTool.tool(value="background", interface=running_tool_events(7), run_in_background=True)

            assert result.status == "tool is running in background"
            # The start frame is already on the wire before the spawned task runs.
            assert without_tool_call_id(tool_events(output)) == [
                {
                    "type": "tool_event",
                    "request_id": "r1",
                    "phase": "start",
                    "name": "echo_test",
                    "args": {"value": "background"},
                    "subagent_name": None,
                    "subagent_id": None,
                }
            ]

            await captured[0]

        frames = tool_events(output)
        assert len(frames) == 2
        assert frames[1]["tool_call_id"] == frames[0]["tool_call_id"]
        assert without_tool_call_id([frames[1]]) == [
            {
                "type": "tool_event",
                "request_id": "r1",
                "phase": "end",
                "name": "echo_test",
                "ok": True,
                "subagent_name": None,
                "subagent_id": None,
            }
        ]

    @pytest.mark.asyncio
    async def test_background_run_after_end_request_uses_retained_request(self) -> None:
        """A background run whose task completes post-settle still correlates."""
        instance, output = runner()

        await instance._handle_message(initialize({"tool_events": True}))
        instance.begin_request(7, "r1")

        captured: list[Any] = []
        with (
            patch(
                "chibi.services.providers.tools.tool.task_manager.run_task",
                side_effect=self.capture_coro(captured),
            ),
            patch("chibi.services.bot.handle_tool_response", new=AsyncMock(return_value=None)),
        ):
            await EchoTool.tool(value="delegation", interface=running_tool_events(7), run_in_background=True)

            # The parent's terminal frame settles the request before the task runs.
            instance.end_request(7, "r1")

            await captured[0]

        frames = tool_events(output)
        assert [frame["phase"] for frame in frames] == ["start", "end"]
        assert all(frame["request_id"] == "r1" for frame in frames)

    @pytest.mark.asyncio
    async def test_background_delivery_failure_reports_not_ok(self) -> None:
        """A raised exception in the background task emits an end frame with ok false."""
        instance, output = runner()

        await instance._handle_message(initialize({"tool_events": True}))
        instance.begin_request(7, "r1")

        captured: list[Any] = []
        with (
            patch(
                "chibi.services.providers.tools.tool.task_manager.run_task",
                side_effect=self.capture_coro(captured),
            ),
            patch("chibi.services.bot.handle_tool_response", new=AsyncMock(side_effect=RuntimeError("send failed"))),
        ):
            await EchoTool.tool(value="failing-send", interface=running_tool_events(7), run_in_background=True)

            with pytest.raises(RuntimeError, match="send failed"):
                await captured[0]

        frames = tool_events(output)
        frames = tool_events(output)
        assert [frame["phase"] for frame in frames] == ["start", "end"]
        assert frames[1]["ok"] is False
        assert frames[1]["result_preview"] == "send failed"

    @pytest.mark.asyncio
    async def test_background_error_response_reports_not_ok(self) -> None:
        """An error-status background response emits ok false without raising.

        A tool function that fails internally is resolved by
        ``_get_tool_call_result`` into an error-status response, which the
        background path delivers through the interface and reports on the end
        frame; no exception propagates to the task manager.
        """
        instance, output = runner()

        await instance._handle_message(initialize({"tool_events": True}))
        instance.begin_request(7, "r1")

        captured: list[Any] = []
        with (
            patch(
                "chibi.services.providers.tools.tool.task_manager.run_task",
                side_effect=self.capture_coro(captured),
            ),
            patch("chibi.services.bot.handle_tool_response", new=AsyncMock(return_value=None)),
        ):
            await ErrorTool.tool(interface=running_tool_events(7), run_in_background=True)

            response = await captured[0]

        assert response.status == "error"
        frames = tool_events(output)
        assert [frame["phase"] for frame in frames] == ["start", "end"]
        assert frames[1]["ok"] is False
        assert frames[1]["result_preview"] == "boom"

    @pytest.mark.asyncio
    async def test_background_run_on_closed_interface_emits_nothing(self) -> None:
        """A background run on an already-finished interface emits nothing."""
        instance, output = runner()

        await instance._handle_message(initialize({"tool_events": True}))
        instance.begin_request(7, "r1")

        def swallow(coro: Any, **kwargs: Any) -> None:
            coro.close()
            return None

        closed = SimpleNamespace(thread_id=7, is_closed=True)
        with patch("chibi.services.providers.tools.tool.task_manager.run_task", side_effect=swallow):
            result = await EchoTool.tool(value="closed-bg", interface=closed, run_in_background=True)

        assert result.status == "tool is running in background"
        assert tool_events(output) == []


class TestNoEmission:
    """Paths that must never emit a tool_event frame."""

    @pytest.mark.asyncio
    async def test_no_capability_emits_nothing(self) -> None:
        """Without the opt-in no frames are emitted, even for a live request."""
        instance, output = runner()

        await instance._handle_message(initialize())
        instance.begin_request(7, "r1")

        await EchoTool.tool(value="no-optin", interface=running_tool_events(7))

        assert tool_events(output) == []

    @pytest.mark.asyncio
    async def test_background_run_without_optin_emits_nothing(self) -> None:
        """A run_in_background call without the tool_events opt-in emits nothing."""
        instance, output = runner()

        await instance._handle_message(initialize())
        instance.begin_request(7, "r1")

        def swallow(coro: Any, **kwargs: Any) -> None:
            coro.close()
            return None

        with patch("chibi.services.providers.tools.tool.task_manager.run_task", side_effect=swallow):
            result = await EchoTool.tool(value="background", interface=running_tool_events(7), run_in_background=True)

        assert result.status == "tool is running in background"
        assert tool_events(output) == []

    @pytest.mark.asyncio
    async def test_interface_less_call_without_caller_thread_id_emits_nothing(self) -> None:
        """A call with no interface and no caller thread id emits nothing."""
        instance, output = runner()

        await instance._handle_message(initialize({"tool_events": True}))
        instance.begin_request(7, "r1")

        await EchoTool.tool(value="no-interface", interface=None)

        assert tool_events(output) == []

    @pytest.mark.asyncio
    async def test_closed_interface_emits_nothing(self) -> None:
        """A call on an already-finished request emits nothing."""
        instance, output = runner()

        await instance._handle_message(initialize({"tool_events": True}))
        instance.begin_request(7, "r1")

        closed = SimpleNamespace(thread_id=7, is_closed=True)
        await EchoTool.tool(value="closed", interface=closed)

        assert tool_events(output) == []

    @pytest.mark.asyncio
    async def test_no_active_request_emits_nothing(self) -> None:
        """With no live request on the thread the sink drops the frames."""
        instance, output = runner()

        await instance._handle_message(initialize({"tool_events": True}))

        await EchoTool.tool(value="no-request", interface=running_tool_events(7))

        assert tool_events(output) == []

    @pytest.mark.asyncio
    async def test_after_end_request_emits_with_retained_request(self) -> None:
        """A call after the request was retired still emits with the retained id.

        Continuation turns spawned by ``send_tool_answer`` never call
        ``begin_request``, so post-settle frames resolve the request id from
        the per-thread last-request slot kept by ``end_request``.
        """
        instance, output = runner()

        await instance._handle_message(initialize({"tool_events": True}))
        instance.begin_request(7, "r1")
        instance.end_request(7, "r1")

        await EchoTool.tool(value="after-end", interface=running_tool_events(7))

        frames = tool_events(output)
        assert [frame["phase"] for frame in frames] == ["start", "end"]
        assert all(frame["request_id"] == "r1" for frame in frames)


class TestSubagentEmission:
    """Sub-agent-internal calls emit frames correlated to the parent request.

    A sub-agent tool call has no interface (the parent's interface object is
    never propagated), but the provider layer injects the parent session's
    ``caller_thread_id`` into every tool payload. The emission falls back to
    it, so the sink resolves the parent request id from the active-request
    map and the desktop frontend renders the bubble on the parent message.
    """

    @pytest.mark.asyncio
    async def test_subagent_call_emits_frames_correlated_to_parent_request(self) -> None:
        """An interface-less call with caller_thread_id emits start/end frames."""
        instance, output = runner()

        await instance._handle_message(initialize({"tool_events": True}))
        instance.begin_request(7, "r1")

        result = await EchoTool.tool(
            value="subagent-work",
            interface=None,
            caller_thread_id=7,
            caller_storage_id=3,
            caller_model="sub-model",
            caller_provider="sub-provider",
        )

        assert result.status == "ok"
        frames = tool_events(output)
        assert without_tool_call_id(frames) == [
            {
                "type": "tool_event",
                "request_id": "r1",
                "phase": "start",
                "name": "echo_test",
                "args": {"value": "subagent-work"},
                "subagent_name": None,
                "subagent_id": None,
            },
            {
                "type": "tool_event",
                "request_id": "r1",
                "phase": "end",
                "name": "echo_test",
                "ok": True,
                "result_preview": '{"echo": "subagent-work"}',
                "subagent_name": None,
                "subagent_id": None,
            },
        ]
        assert frames[0]["tool_call_id"]
        assert frames[1]["tool_call_id"] == frames[0]["tool_call_id"]

    @pytest.mark.asyncio
    async def test_subagent_context_keys_are_stripped_from_args(self) -> None:
        """Injected session-context keys never leak into the frame args."""
        instance, output = runner()

        await instance._handle_message(initialize({"tool_events": True}))
        instance.begin_request(7, "r1")

        await EchoTool.tool(
            value="leak-check",
            interface=None,
            caller_thread_id=7,
            caller_storage_id=3,
        )

        start = tool_events(output)[0]
        assert start["args"] == {"value": "leak-check"}

    @pytest.mark.asyncio
    async def test_failed_subagent_tool_reports_not_ok(self) -> None:
        """A failing sub-agent tool emits a paired end frame with ok false."""
        instance, output = runner()

        await instance._handle_message(initialize({"tool_events": True}))
        instance.begin_request(7, "r1")

        result = await ErrorTool.tool(interface=None, caller_thread_id=7)

        assert result.status == "error"
        frames = tool_events(output)
        assert [frame["phase"] for frame in frames] == ["start", "end"]
        assert frames[1]["ok"] is False
        assert frames[1]["result_preview"] == "boom"

    @pytest.mark.asyncio
    async def test_nested_subagent_call_correlates_to_same_request(self) -> None:
        """A sub-sub-agent call (same caller thread, no interface) also emits."""
        instance, output = runner()

        await instance._handle_message(initialize({"tool_events": True}))
        instance.begin_request(7, "r1")

        await EchoTool.tool(
            value="nested",
            interface=None,
            caller_thread_id=7,
        )

        frames = tool_events(output)
        assert [frame["phase"] for frame in frames] == ["start", "end"]
        assert all(frame["request_id"] == "r1" for frame in frames)

    @pytest.mark.asyncio
    async def test_subagent_call_without_optin_emits_nothing(self) -> None:
        """Without the tool_events opt-in a sub-agent call still emits nothing."""
        instance, output = runner()

        await instance._handle_message(initialize())
        instance.begin_request(7, "r1")

        await EchoTool.tool(value="no-optin", interface=None, caller_thread_id=7)

        assert tool_events(output) == []

    @pytest.mark.asyncio
    async def test_subagent_call_with_no_live_request_emits_nothing(self) -> None:
        """With no live request on the parent thread the sink drops the frames."""
        instance, output = runner()

        await instance._handle_message(initialize({"tool_events": True}))

        await EchoTool.tool(value="no-request", interface=None, caller_thread_id=7)

        assert tool_events(output) == []

    @pytest.mark.asyncio
    async def test_subagent_call_after_end_request_emits_with_retained_request(self) -> None:
        """A sub-agent call on a post-settle parent request still emits.

        Background delegations run their subagents after the master's result
        frame has retired the request; the frames must still correlate to the
        parent request via the retained last-request slot.
        """
        instance, output = runner()

        await instance._handle_message(initialize({"tool_events": True}))
        instance.begin_request(7, "r1")
        instance.end_request(7, "r1")

        result = await EchoTool.tool(value="after-end", interface=None, caller_thread_id=7)

        assert result.status == "ok"
        frames = tool_events(output)
        assert [frame["phase"] for frame in frames] == ["start", "end"]
        assert all(frame["request_id"] == "r1" for frame in frames)


class TestSubagentNameFrame:
    """The optional ``subagent_name`` parameter travels on both frames."""

    @pytest.mark.asyncio
    async def test_subagent_name_is_forwarded_to_start_and_end(self) -> None:
        """A tool called with ``subagent_name`` carries it on both frames."""
        instance, output = runner()

        await instance._handle_message(initialize({"tool_events": True}))
        instance.begin_request(7, "r1")

        await EchoTool.tool(value="named", subagent_name="Researcher", interface=running_tool_events(7))

        frames = tool_events(output)
        assert [frame["subagent_name"] for frame in frames] == ["Researcher", "Researcher"]

    @pytest.mark.asyncio
    async def test_subagent_name_is_trimmed_and_capped(self) -> None:
        """The name is stripped of surrounding whitespace and capped at 80 chars."""
        instance, output = runner()

        await instance._handle_message(initialize({"tool_events": True}))
        instance.begin_request(7, "r1")

        oversized = "x" * 200
        await EchoTool.tool(value="capped", subagent_name=oversized, interface=running_tool_events(7))

        frames = tool_events(output)
        assert all(len(frame["subagent_name"]) == 80 for frame in frames)

    @pytest.mark.asyncio
    async def test_whitespace_only_subagent_name_resolves_to_null(self) -> None:
        """A whitespace-only name is dropped and the frame carries null."""
        instance, output = runner()

        await instance._handle_message(initialize({"tool_events": True}))
        instance.begin_request(7, "r1")

        await EchoTool.tool(value="blank", subagent_name="   ", interface=running_tool_events(7))

        frames = tool_events(output)
        assert all(frame["subagent_name"] is None for frame in frames)

    @pytest.mark.asyncio
    async def test_non_string_subagent_name_resolves_to_null(self) -> None:
        """A non-string ``subagent_name`` value never reaches the frame."""
        instance, output = runner()

        await instance._handle_message(initialize({"tool_events": True}))
        instance.begin_request(7, "r1")

        await EchoTool.tool(value="typed", subagent_name=123, interface=running_tool_events(7))

        frames = tool_events(output)
        assert all(frame["subagent_name"] is None for frame in frames)

    @pytest.mark.asyncio
    async def test_background_run_carries_subagent_name_on_end_frame(self) -> None:
        """A background run forwards the name to both its frames."""
        instance, output = runner()

        await instance._handle_message(initialize({"tool_events": True}))
        instance.begin_request(7, "r1")

        captured: list[Any] = []
        with (
            patch(
                "chibi.services.providers.tools.tool.task_manager.run_task",
                side_effect=self.capture_coro(captured),
            ),
            patch("chibi.services.bot.handle_tool_response", new=AsyncMock(return_value=None)),
        ):
            await EchoTool.tool(
                value="bg-named", subagent_name="Builder", interface=running_tool_events(7), run_in_background=True
            )

            await captured[0]

        frames = tool_events(output)
        assert [frame["subagent_name"] for frame in frames] == ["Builder", "Builder"]

    @staticmethod
    def capture_coro(captured: list[Any]) -> Any:
        """Build a ``run_task`` stand-in that collects the spawned coroutine.

        Args:
            captured: List the spawned coroutines are appended to.

        Returns:
            A synchronous ``run_task`` replacement.
        """

        def run_task(coro: Any, **kwargs: Any) -> None:
            captured.append(coro)

        return run_task


class TestSubagentAttributionEndToEnd:
    """SubagentInterface -> Provider.call_functions -> tool_event frame."""

    @pytest.mark.asyncio
    async def test_subagent_interface_id_reaches_the_frame(self) -> None:
        """A call dispatched for a subagent instance emits its id as ``subagent_id``."""
        from chibi.interfaces.subagent_interface import SubagentInterface
        from chibi.services.providers.provider import Provider
        from chibi.services.providers.tools.schemas import ToolCallSchema

        instance, output = runner()
        await instance._handle_message(initialize({"tool_events": True}))
        instance.begin_request(7, "r1")

        RegisteredChibiTools.tools_map[EchoTool.name] = EchoTool
        try:
            subagent_interface = SubagentInterface(user_id=1, storage_id=1, thread_id=7, subagent_id="sa-xyz")
            await Provider.call_functions(
                cast(Any, SimpleNamespace()),
                calls=[ToolCallSchema(tool_name=EchoTool.name, args={"value": "delegated"})],
                caller_model="m",
                caller_provider="p",
                user_id=1,
                interface=None,
                tool_interface=subagent_interface,
                caller_storage_id=1,
                caller_thread_id=7,
            )
        finally:
            RegisteredChibiTools.tools_map.pop(EchoTool.name, None)

        frames = tool_events(output)
        assert [frame["phase"] for frame in frames] == ["start", "end"]
        assert [frame["subagent_id"] for frame in frames] == ["sa-xyz", "sa-xyz"]
        assert frames[0]["tool_call_id"] == frames[1]["tool_call_id"]

    @pytest.mark.asyncio
    async def test_parent_call_through_call_functions_has_no_subagent_id(self) -> None:
        """A top-level call dispatched with a live interface emits a null ``subagent_id``."""
        from chibi.services.providers.provider import Provider
        from chibi.services.providers.tools.schemas import ToolCallSchema

        instance, output = runner()
        await instance._handle_message(initialize({"tool_events": True}))
        instance.begin_request(7, "r1")

        RegisteredChibiTools.tools_map[EchoTool.name] = EchoTool
        try:
            await Provider.call_functions(
                cast(Any, SimpleNamespace()),
                calls=[ToolCallSchema(tool_name=EchoTool.name, args={"value": "top"})],
                caller_model="m",
                caller_provider="p",
                user_id=1,
                interface=cast(Any, SimpleNamespace(thread_id=7, storage_id=1, is_closed=False)),
                caller_storage_id=1,
                caller_thread_id=7,
            )
        finally:
            RegisteredChibiTools.tools_map.pop(EchoTool.name, None)

        frames = tool_events(output)
        assert [frame["subagent_id"] for frame in frames] == [None, None]


class TestToolCallIdFrame:
    """The stable tool-call id: minted on start, echoed verbatim on end."""

    @pytest.mark.asyncio
    async def test_foreground_pair_shares_one_non_empty_id(self) -> None:
        """Start and end frames of one call carry the same non-empty id."""
        instance, output = runner()

        await instance._handle_message(initialize({"tool_events": True}))
        instance.begin_request(7, "r1")

        await EchoTool.tool(value="paired", interface=running_tool_events(7))

        frames = tool_events(output)
        assert [frame["phase"] for frame in frames] == ["start", "end"]
        tool_call_id = frames[0]["tool_call_id"]
        assert isinstance(tool_call_id, str)
        assert tool_call_id
        assert frames[1]["tool_call_id"] == tool_call_id

    @pytest.mark.asyncio
    async def test_consecutive_calls_get_distinct_ids(self) -> None:
        """Two sequential calls never share a tool-call id."""
        instance, output = runner()

        await instance._handle_message(initialize({"tool_events": True}))
        instance.begin_request(7, "r1")

        await EchoTool.tool(value="first", interface=running_tool_events(7))
        await EchoTool.tool(value="second", interface=running_tool_events(7))

        frames = tool_events(output)
        assert len(frames) == 4
        first_id, second_id = frames[0]["tool_call_id"], frames[2]["tool_call_id"]
        assert first_id != second_id
        assert frames[1]["tool_call_id"] == first_id
        assert frames[3]["tool_call_id"] == second_id

    @pytest.mark.asyncio
    async def test_failed_call_echoes_the_start_id_on_the_error_end(self) -> None:
        """A failing call's end frame carries the id its start frame minted."""
        instance, output = runner()

        await instance._handle_message(initialize({"tool_events": True}))
        instance.begin_request(7, "r1")

        await ErrorTool.tool(interface=running_tool_events(7))

        frames = tool_events(output)
        assert [frame["phase"] for frame in frames] == ["start", "end"]
        assert frames[0]["tool_call_id"]
        assert frames[1]["tool_call_id"] == frames[0]["tool_call_id"]
        assert frames[1]["ok"] is False

    @pytest.mark.asyncio
    async def test_background_pair_shares_one_non_empty_id(self) -> None:
        """A background run echoes its start-frame id on the completion frame."""
        instance, output = runner()

        await instance._handle_message(initialize({"tool_events": True}))
        instance.begin_request(7, "r1")

        captured: list[Any] = []
        with (
            patch(
                "chibi.services.providers.tools.tool.task_manager.run_task",
                side_effect=TestBackgroundEmission.capture_coro(captured),
            ),
            patch("chibi.services.bot.handle_tool_response", new=AsyncMock(return_value=None)),
        ):
            await EchoTool.tool(value="bg-id", interface=running_tool_events(7), run_in_background=True)
            await captured[0]

        frames = tool_events(output)
        assert [frame["phase"] for frame in frames] == ["start", "end"]
        assert frames[0]["tool_call_id"]
        assert frames[1]["tool_call_id"] == frames[0]["tool_call_id"]

    @pytest.mark.asyncio
    async def test_auto_background_pair_shares_one_non_empty_id(self) -> None:
        """A detached auto-background call echoes its start-frame id once."""
        instance, output = runner()

        await instance._handle_message(initialize({"tool_events": True}))
        instance.begin_request(7, "r1")

        previous_threshold = EchoTool.auto_background_after
        EchoTool.auto_background_after = 0.01
        try:
            with patch("chibi.services.bot.handle_tool_response", new=AsyncMock(return_value=None)):
                await EchoTool.tool(value="auto-bg", interface=running_tool_events(7))
                for _ in range(200):
                    if len(tool_events(output)) == 2:
                        break
                    await asyncio.sleep(0.01)
        finally:
            EchoTool.auto_background_after = previous_threshold

        frames = tool_events(output)
        assert [frame["phase"] for frame in frames] == ["start", "end"]
        assert frames[0]["tool_call_id"]
        assert frames[1]["tool_call_id"] == frames[0]["tool_call_id"]


class TestSubagentAttributionFrame:
    """``subagent_id`` is set only on frames of calls issued inside a subagent."""

    @pytest.mark.asyncio
    async def test_parent_level_call_carries_null_subagent_id(self) -> None:
        """A top-level call has no subagent attribution on either frame."""
        instance, output = runner()

        await instance._handle_message(initialize({"tool_events": True}))
        instance.begin_request(7, "r1")

        await EchoTool.tool(value="parent", interface=running_tool_events(7))

        frames = tool_events(output)
        assert [frame["subagent_id"] for frame in frames] == [None, None]

    @pytest.mark.asyncio
    async def test_subagent_internal_call_carries_the_subagent_id(self) -> None:
        """An interface-less call from a subagent payload carries its id on both frames."""
        instance, output = runner()

        await instance._handle_message(initialize({"tool_events": True}))
        instance.begin_request(7, "r1")

        await EchoTool.tool(
            value="nested-work",
            interface=None,
            caller_thread_id=7,
            caller_storage_id=3,
            caller_subagent_id="abc123",
        )

        frames = tool_events(output)
        assert [frame["subagent_id"] for frame in frames] == ["abc123", "abc123"]
        assert frames[0]["tool_call_id"] == frames[1]["tool_call_id"]

    @pytest.mark.asyncio
    async def test_subagent_id_is_not_leaked_into_args(self) -> None:
        """The injected subagent attribution never appears in the frame args."""
        instance, output = runner()

        await instance._handle_message(initialize({"tool_events": True}))
        instance.begin_request(7, "r1")

        await EchoTool.tool(
            value="no-leak",
            interface=None,
            caller_thread_id=7,
            caller_subagent_id="abc123",
        )

        assert tool_events(output)[0]["args"] == {"value": "no-leak"}

    @pytest.mark.asyncio
    async def test_blank_subagent_id_resolves_to_null(self) -> None:
        """A blank attribution value never reaches the frame."""
        instance, output = runner()

        await instance._handle_message(initialize({"tool_events": True}))
        instance.begin_request(7, "r1")

        await EchoTool.tool(value="blank-id", interface=None, caller_thread_id=7, caller_subagent_id="   ")

        frames = tool_events(output)
        assert [frame["subagent_id"] for frame in frames] == [None, None]

    @pytest.mark.asyncio
    async def test_background_subagent_call_carries_subagent_id(self) -> None:
        """A background call issued inside a subagent keeps the attribution on both frames."""
        instance, output = runner()

        await instance._handle_message(initialize({"tool_events": True}))
        instance.begin_request(7, "r1")

        captured: list[Any] = []
        with (
            patch(
                "chibi.services.providers.tools.tool.task_manager.run_task",
                side_effect=TestBackgroundEmission.capture_coro(captured),
            ),
            patch("chibi.services.bot.handle_tool_response", new=AsyncMock(return_value=None)),
        ):
            await EchoTool.tool(
                value="bg-nested",
                interface=running_tool_events(7),
                caller_subagent_id="abc123",
                run_in_background=True,
            )
            await captured[0]

        frames = tool_events(output)
        assert [frame["subagent_id"] for frame in frames] == ["abc123", "abc123"]
        assert frames[0]["tool_call_id"] == frames[1]["tool_call_id"]


class TestWriteFailureResilience:
    """A broken stdout during tool_event emission must not break the request."""

    @pytest.mark.asyncio
    async def test_write_failure_is_swallowed(self) -> None:
        """A failing tool_event write raises nothing at the emission site."""
        instance, output = runner()

        async def failing_writer(message: dict[str, Any]) -> None:
            if message.get("type") == "tool_event":
                raise RuntimeError("stdout pipe is broken")
            output.append(message)

        instance.__dict__["_write_line"] = failing_writer
        await instance._handle_message(initialize({"tool_events": True}))
        instance.begin_request(7, "r1")

        result = await EchoTool.tool(value="broken-pipe", interface=running_tool_events(7))

        assert result.status == "ok"
        assert tool_events(output) == []
