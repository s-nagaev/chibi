"""Auto-background detach for delivering-interface tool calls."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from openai.types.chat import ChatCompletionToolParam
from openai.types.shared_params import FunctionDefinition

from chibi.config import gpt_settings
from chibi.interfaces.subagent_interface import SubagentInterface
from chibi.models import Message
from chibi.services.events.tool_events import tool_event_tracker
from chibi.services.providers.terminal_calls import background_work_pending
from chibi.services.providers.tools import cmd as cmd_module
from chibi.services.providers.tools.cmd import RunCommandInTerminalTool
from chibi.services.providers.tools.tool import (
    BACKGROUND_RUNNING_DETAILS,
    BACKGROUND_RUNNING_RESULT,
    BACKGROUND_RUNNING_STATUS,
    ChibiTool,
)
from chibi.services.providers.tools.utils import CallTracker
from chibi.services.task_manager import task_manager

DETACH_THRESHOLD = 0.05
SLOW_DELAY = 0.25


class SleepTool(ChibiTool):
    """Test-only tool whose call takes a controllable amount of time."""

    register = False
    run_in_background_by_default = False
    name = "sleep_test"
    definition = ChatCompletionToolParam(
        type="function",
        function=FunctionDefinition(
            name="sleep_test",
            description="Sleep, then report.",
            parameters={"type": "object", "properties": {}, "required": []},
        ),
    )

    @classmethod
    async def function(cls, delay: float = 0.0, **kwargs: Any) -> dict[str, Any]:
        """Wait ``delay`` seconds, then report the wait.

        Args:
            delay: Seconds to wait before reporting.
            **kwargs: The tool payload.

        Returns:
            The marker the assertions look for.
        """
        await asyncio.sleep(delay)
        return {"slept": delay}


class RecordingSink:
    """Minimal tool-event sink recording the lifecycle calls it receives."""

    def __init__(self) -> None:
        """Initialize empty recordings."""
        self.started: list[dict[str, Any]] = []
        self.finished: list[dict[str, Any]] = []

    async def tool_started(
        self,
        thread_id: int,
        name: str,
        args: dict[str, Any],
        tool_call_id: str,
        subagent_name: str | None = None,
        subagent_id: str | None = None,
    ) -> None:
        """Record a start frame.

        Args:
            thread_id: Session thread of the call.
            name: Tool name.
            args: Model-supplied tool arguments.
            tool_call_id: Stable id of this tool call.
            subagent_name: Subagent name carried on the frame.
            subagent_id: Subagent instance id carried on the frame.
        """
        self.started.append(
            {
                "thread_id": thread_id,
                "name": name,
                "args": args,
                "tool_call_id": tool_call_id,
                "subagent_name": subagent_name,
                "subagent_id": subagent_id,
            }
        )

    async def tool_finished(
        self,
        thread_id: int,
        name: str,
        ok: bool,
        result_preview: str | None,
        tool_call_id: str,
        subagent_name: str | None = None,
        subagent_id: str | None = None,
    ) -> None:
        """Record an end frame.

        Args:
            thread_id: Session thread of the call.
            name: Tool name.
            ok: Whether the call succeeded.
            result_preview: Preview of the tool result.
            tool_call_id: Stable id of this tool call.
            subagent_name: Subagent name carried on the frame.
            subagent_id: Subagent instance id carried on the frame.
        """
        self.finished.append(
            {
                "thread_id": thread_id,
                "name": name,
                "ok": ok,
                "result_preview": result_preview,
                "tool_call_id": tool_call_id,
                "subagent_name": subagent_name,
                "subagent_id": subagent_id,
            }
        )


def delivering_interface(thread_id: int = 7) -> SimpleNamespace:
    """Build an open interface that may deliver to the user.

    Args:
        thread_id: The thread id reported by the interface.

    Returns:
        An interface stand-in whose delivery channel is open.
    """
    return SimpleNamespace(thread_id=thread_id, is_closed=False, delivers_to_user=True)


@pytest.fixture(autouse=True)
def tool_state_cleanup() -> Any:
    """Reset the detach threshold, the event sink, the call tracker and the task manager.

    The task manager is a process-wide singleton and another test module
    leaves it in its shutdown state, which would refuse every handover.
    """
    was_shutting_down = task_manager._shutting_down
    task_manager._shutting_down = False
    yield
    SleepTool.auto_background_after = None
    tool_event_tracker.set_sink(None)
    CallTracker()._calls.clear()
    task_manager._shutting_down = was_shutting_down


class TestForegroundStaysSynchronous:
    """Calls that finish inside the threshold keep ordinary foreground behaviour."""

    @pytest.mark.asyncio
    async def test_fast_call_returns_its_result_without_a_handover(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """A call that finishes in time is answered directly, never backgrounded."""
        monkeypatch.setattr(SleepTool, "auto_background_after", 1.0)
        with (
            patch("chibi.services.providers.tools.tool.task_manager.run_task") as run_task,
            patch("chibi.services.bot.handle_tool_response", new=AsyncMock()) as handle,
        ):
            response = await SleepTool.tool(delay=0.0, user_id=1, interface=delivering_interface())

        assert response.status == "ok"
        assert response.result == {"slept": 0.0}
        assert response.additional_details is None
        run_task.assert_not_called()
        handle.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_fast_call_emits_one_start_and_one_end_frame(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """A call finishing before the threshold closes its own frame pair."""
        monkeypatch.setattr(SleepTool, "auto_background_after", 1.0)
        sink = RecordingSink()
        tool_event_tracker.set_sink(sink)

        response = await SleepTool.tool(delay=0.0, user_id=1, interface=delivering_interface(), caller_model="m")

        assert response.status == "ok"
        assert [frame["name"] for frame in sink.started] == ["sleep_test"]
        assert [frame["ok"] for frame in sink.finished] == [True]
        assert sink.finished[0]["result_preview"] == json.dumps({"slept": 0.0}, ensure_ascii=False)
        assert sink.started[0]["thread_id"] == 7
        assert sink.finished[0]["thread_id"] == 7
        assert sink.started[0]["tool_call_id"]
        assert sink.finished[0]["tool_call_id"] == sink.started[0]["tool_call_id"]
        assert sink.started[0]["subagent_id"] is None
        assert sink.finished[0]["subagent_id"] is None

    @pytest.mark.asyncio
    async def test_no_threshold_configured_keeps_the_plain_foreground_path(self) -> None:
        """A tool without a threshold never races, however long the call runs."""
        with patch("chibi.services.providers.tools.tool.task_manager.run_task") as run_task:
            response = await SleepTool.tool(delay=0.1, user_id=1, interface=delivering_interface())

        assert response.status == "ok"
        assert response.result == {"slept": 0.1}
        run_task.assert_not_called()

    @pytest.mark.asyncio
    async def test_interface_less_call_stays_synchronous(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """A call without an interface cannot deliver, so it is never detached."""
        monkeypatch.setattr(SleepTool, "auto_background_after", DETACH_THRESHOLD)
        with patch("chibi.services.providers.tools.tool.task_manager.run_task") as run_task:
            response = await SleepTool.tool(delay=0.15, user_id=1, caller_thread_id=7)

        assert response.status == "ok"
        assert response.result == {"slept": 0.15}
        run_task.assert_not_called()


class TestDetach:
    """Calls that outlive the threshold are handed to the task manager."""

    @pytest.mark.asyncio
    async def test_slow_call_answers_immediately_with_the_background_response(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The model is answered at the threshold, before the call finishes."""
        monkeypatch.setattr(SleepTool, "auto_background_after", DETACH_THRESHOLD)
        with patch("chibi.services.bot.handle_tool_response", new=AsyncMock()) as handle:
            response = await SleepTool.tool(delay=SLOW_DELAY, user_id=1, interface=delivering_interface())

            assert response.status == BACKGROUND_RUNNING_STATUS
            assert response.result == BACKGROUND_RUNNING_RESULT
            assert response.additional_details == BACKGROUND_RUNNING_DETAILS
            handle.assert_not_awaited()

            await asyncio.sleep(SLOW_DELAY + 0.1)

        handle.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_detached_result_is_delivered_when_the_call_finishes(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """The handed-over call delivers its real result to the user."""
        monkeypatch.setattr(SleepTool, "auto_background_after", DETACH_THRESHOLD)
        interface = delivering_interface()
        with patch("chibi.services.bot.handle_tool_response", new=AsyncMock()) as handle:
            await SleepTool.tool(delay=SLOW_DELAY, user_id=1, interface=interface)
            await asyncio.sleep(SLOW_DELAY + 0.1)

        assert handle.await_args is not None
        delivered_response = handle.await_args.kwargs["tool_response"]
        assert delivered_response.status == "ok"
        assert delivered_response.result == {"slept": SLOW_DELAY}
        assert handle.await_args.kwargs["interface"] is interface

    @pytest.mark.asyncio
    async def test_detached_call_emits_one_start_at_launch_and_one_end_at_completion(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The detach keeps exactly one frame pair over the whole lifecycle."""
        monkeypatch.setattr(SleepTool, "auto_background_after", DETACH_THRESHOLD)
        sink = RecordingSink()
        tool_event_tracker.set_sink(sink)
        with patch("chibi.services.bot.handle_tool_response", new=AsyncMock()):
            await SleepTool.tool(delay=SLOW_DELAY, user_id=1, interface=delivering_interface(), caller_model="m")

            assert [frame["name"] for frame in sink.started] == ["sleep_test"]
            assert sink.finished == []

            await asyncio.sleep(SLOW_DELAY + 0.1)

        assert [frame["ok"] for frame in sink.finished] == [True]
        assert sink.finished[0]["result_preview"] == json.dumps({"slept": SLOW_DELAY}, ensure_ascii=False)
        assert sink.finished[0]["tool_call_id"] == sink.started[0]["tool_call_id"]

    @pytest.mark.asyncio
    async def test_detached_call_without_an_event_sink_emits_no_frames(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Without a bound sink the detach emits nothing at all."""
        monkeypatch.setattr(SleepTool, "auto_background_after", DETACH_THRESHOLD)
        sink = RecordingSink()
        with patch("chibi.services.bot.handle_tool_response", new=AsyncMock()):
            response = await SleepTool.tool(delay=SLOW_DELAY, user_id=1, interface=delivering_interface())
            await asyncio.sleep(SLOW_DELAY + 0.1)

        assert response.status == BACKGROUND_RUNNING_STATUS
        assert sink.started == []
        assert sink.finished == []

    @pytest.mark.asyncio
    async def test_detached_response_keeps_the_pending_obligation_open(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """The detach response is a pending background obligation until its wake."""
        monkeypatch.setattr(SleepTool, "auto_background_after", DETACH_THRESHOLD)
        with patch("chibi.services.bot.handle_tool_response", new=AsyncMock()):
            response = await SleepTool.tool(delay=SLOW_DELAY, user_id=1, interface=delivering_interface())
            await asyncio.sleep(SLOW_DELAY + 0.1)

        dispatch = Message(role="tool", content=response.model_dump_json())
        wake = Message(
            role="user",
            content=json.dumps(
                {
                    "type": "tool response",
                    "tool_name": SleepTool.name,
                    "tool_response": {"tool_name": SleepTool.name, "status": "ok", "result": {}},
                }
            ),
        )

        assert background_work_pending([dispatch]) is True
        assert background_work_pending([dispatch, wake]) is False


class TestExplicitBackground:
    """An explicit background request keeps the pre-existing behaviour."""

    @pytest.mark.asyncio
    async def test_explicit_background_skips_the_race(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """run_in_background=True answers with the background response at once."""
        monkeypatch.setattr(SleepTool, "auto_background_after", 60.0)
        captured: list[Any] = []

        def capture_run_task(coro: Any, **kwargs: Any) -> None:
            captured.append(coro)

        with (
            patch("chibi.services.providers.tools.tool.task_manager.run_task", side_effect=capture_run_task),
            patch("chibi.services.bot.handle_tool_response", new=AsyncMock()),
        ):
            response = await SleepTool.tool(
                delay=0.0, user_id=1, interface=delivering_interface(), run_in_background=True
            )
            assert response.status == BACKGROUND_RUNNING_STATUS
            await captured[0]

        assert len(captured) == 1


class TestSubagentInterface:
    """A detached sub-agent interface resolves its calls inside the delegation."""

    @pytest.mark.asyncio
    async def test_subagent_call_stays_synchronous(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """An interface that cannot deliver never detaches, however slow the call."""
        monkeypatch.setattr(SleepTool, "auto_background_after", DETACH_THRESHOLD)
        interface = SubagentInterface(user_id=1, storage_id=99, thread_id=42)
        with (
            patch("chibi.services.providers.tools.tool.task_manager.run_task") as run_task,
            patch("chibi.services.bot.handle_tool_response", new=AsyncMock()) as handle,
        ):
            response = await SleepTool.tool(delay=0.15, user_id=1, interface=interface)

        assert response.status == "ok"
        assert response.result == {"slept": 0.15}
        run_task.assert_not_called()
        handle.assert_not_awaited()


class TestShutdownHandover:
    """A refused handover reports an error instead of a fake background status."""

    @pytest.mark.asyncio
    async def test_refused_handover_returns_an_error_and_cancels_the_call(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """No background status is returned when the task manager takes no work."""
        monkeypatch.setattr(SleepTool, "auto_background_after", DETACH_THRESHOLD)
        sink = RecordingSink()
        tool_event_tracker.set_sink(sink)
        with (
            patch("chibi.services.providers.tools.tool.task_manager.run_task", return_value=None),
            patch("chibi.services.bot.handle_tool_response", new=AsyncMock()) as handle,
        ):
            response = await SleepTool.tool(delay=SLOW_DELAY, user_id=1, interface=delivering_interface())
            await asyncio.sleep(SLOW_DELAY + 0.1)

        assert response.status == "error"
        assert response.status != BACKGROUND_RUNNING_STATUS
        assert "shutting down" in str(response.result)
        handle.assert_not_awaited()
        assert [frame["ok"] for frame in sink.finished] == [False]

    @pytest.mark.asyncio
    async def test_shutdown_task_manager_cancels_the_adopted_task(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """The real task manager cancels a running task it refuses to adopt."""
        monkeypatch.setattr(task_manager, "_shutting_down", True)
        monkeypatch.setattr(SleepTool, "auto_background_after", DETACH_THRESHOLD)
        with patch("chibi.services.bot.handle_tool_response", new=AsyncMock()) as handle:
            response = await SleepTool.tool(delay=SLOW_DELAY, user_id=1, interface=delivering_interface())
            await asyncio.sleep(SLOW_DELAY + 0.1)

        assert response.status == "error"
        handle.assert_not_awaited()


class TestCommandToolThreshold:
    """The terminal tool reads its threshold from the settings on every call."""

    def test_setting_change_applies_to_the_next_call(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """The live setting, not the import-time value, decides the detach."""
        monkeypatch.setattr(gpt_settings, "terminal_auto_background_after_seconds", 60.0)
        assert RunCommandInTerminalTool._auto_background_threshold() == 60.0
        monkeypatch.setattr(gpt_settings, "terminal_auto_background_after_seconds", 0.0)
        assert RunCommandInTerminalTool._auto_background_threshold() is None
        monkeypatch.setattr(gpt_settings, "terminal_auto_background_after_seconds", DETACH_THRESHOLD)
        assert RunCommandInTerminalTool._auto_background_threshold() == DETACH_THRESHOLD

    @pytest.mark.asyncio
    async def test_slow_moderation_alone_detaches_the_command(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """The moderation time counts toward the threshold, so it can trigger the detach."""
        moderator = MagicMock()
        moderator.name = "test_moderator"
        accepted = MagicMock(verdict="accepted", reason="")
        process = MagicMock(returncode=0)
        process.communicate = AsyncMock(return_value=(b"command output", b""))

        async def slow_moderation(*args: Any, **kwargs: Any) -> MagicMock:
            await asyncio.sleep(SLOW_DELAY)
            return accepted

        monkeypatch.setattr(gpt_settings, "terminal_auto_background_after_seconds", DETACH_THRESHOLD)
        with (
            patch.object(cmd_module, "get_moderation_provider", new=AsyncMock(return_value=moderator)),
            patch.object(cmd_module, "moderate_command_for_tool", side_effect=slow_moderation),
            patch("asyncio.create_subprocess_shell", new=AsyncMock(return_value=process)),
            patch("chibi.services.bot.handle_tool_response", new=AsyncMock()) as handle,
        ):
            response = await RunCommandInTerminalTool.tool(
                cmd="echo hi", cwd="/tmp", user_id=1, interface=delivering_interface()
            )

            assert response.status == BACKGROUND_RUNNING_STATUS
            assert response.result == BACKGROUND_RUNNING_RESULT

            await asyncio.sleep(SLOW_DELAY + 0.1)

        assert handle.await_args is not None
        delivered = handle.await_args.kwargs["tool_response"]
        assert delivered.status == "ok"
        assert delivered.result["stdout"] == "command output"
        assert delivered.result["return_code"] == 0
