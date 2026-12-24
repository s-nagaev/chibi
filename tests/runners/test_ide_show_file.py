"""show_file frame coverage for the IDE stdio transport."""

from __future__ import annotations

import asyncio
import json
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest

import chibi.config  # noqa: F401
from chibi.config import application_settings
from chibi.interfaces.stdio_interface import StdioInterface
from chibi.interfaces.stdio_runner import COMMANDS, PROTOCOL_VERSION, StdioRunner
from chibi.services.events.show_file_events import show_file_tracker

READY_FRAME: dict[str, Any] = {
    "type": "ready",
    "protocol_version": PROTOCOL_VERSION,
    "server": {"name": "chibi", "version": "1.0.0"},
    "capabilities": {"commands": COMMANDS, "models": True, "media": True},
}

FILE_PATH = "/tmp/a.md"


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

    The recorder replaces ``_write_line`` so both regular writes and
    fire-and-forget emissions are captured.

    Returns:
        The runner and its mutable captured-frame list.
    """
    instance = StdioRunner()
    recorder = OutputRecorder()
    instance.__dict__["_write_line"] = recorder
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


def show_file_frames(output: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return only the show_file frames from the captured output.

    Args:
        output: Captured frame list.

    Returns:
        The show_file frames in wire order.
    """
    return [frame for frame in output if frame.get("type") == "show_file"]


RUNNERS: list[StdioRunner] = []


@pytest.fixture(autouse=True)
async def show_file_event_cleanup() -> Any:
    """Release the tracker sink, settle emission tasks and reap request tasks."""
    yield
    show_file_tracker.set_sink(None)
    for instance in RUNNERS:
        leaked = [task for task in instance._tasks.values() if not task.done()]
        for task in leaked:
            task.cancel()
        if leaked:
            await asyncio.gather(*leaked, return_exceptions=True)
        await instance.drain_show_files()
    RUNNERS.clear()


class TestHandshake:
    """Capability parsing for the file_viewer opt-in flag."""

    @pytest.mark.asyncio
    async def test_file_viewer_capability_enables_emission(self) -> None:
        """Declaring file_viewer enables the session flag and binds the sink."""
        instance, output = runner()
        RUNNERS.append(instance)

        await instance._handle_message(initialize({"file_viewer": True}))

        assert instance._show_file_enabled is True
        assert show_file_tracker._sink is instance
        assert output[0] == READY_FRAME

    @pytest.mark.asyncio
    async def test_client_without_capability_never_binds_sink(self) -> None:
        """Clients without the capability get no sink and no frames."""
        instance, output = runner()
        RUNNERS.append(instance)

        await instance._handle_message(initialize())

        assert instance._show_file_enabled is False
        assert show_file_tracker._sink is None
        assert output[0] == READY_FRAME

    @pytest.mark.asyncio
    async def test_malformed_capabilities_do_not_enable_emission(self) -> None:
        """Non-object capabilities payloads keep emission off."""
        instance, output = runner()
        RUNNERS.append(instance)

        await instance._handle_message(initialize("not-an-object"))

        assert instance._show_file_enabled is False
        assert show_file_tracker._sink is None
        assert output[0] == READY_FRAME

    @pytest.mark.asyncio
    async def test_later_plain_session_releases_the_sink(self) -> None:
        """A session without the opt-in replaces a previously bound sink."""
        first, _ = runner()
        second, _ = runner()
        RUNNERS.extend([first, second])

        await first._handle_message(initialize({"file_viewer": True}))
        await second._handle_message(initialize())

        assert first._show_file_enabled is True
        assert second._show_file_enabled is False
        assert show_file_tracker._sink is None

    @pytest.mark.asyncio
    async def test_release_clears_own_sink_only(self) -> None:
        """After release the tracker sink is cleared."""
        instance, _ = runner()
        RUNNERS.append(instance)

        await instance._handle_message(initialize({"file_viewer": True}))
        show_file_tracker.release(instance)

        assert show_file_tracker._sink is None
        assert instance._show_file_enabled is True

    @pytest.mark.asyncio
    async def test_run_shutdown_releases_the_sink(self) -> None:
        """The run() finally block releases the tracker sink on EOF."""
        instance, _ = runner()
        lines = [json.dumps(initialize({"file_viewer": True})), ""]
        object.__setattr__(instance, "_read_line", AsyncMock(side_effect=lines))
        original_gate = application_settings.scheduler_tool_enabled
        application_settings.scheduler_tool_enabled = False

        try:
            with patch("chibi.interfaces.stdio_runner.task_manager") as task_manager_mock:
                task_manager_mock.shutdown = AsyncMock()
                await instance.run()
        finally:
            application_settings.scheduler_tool_enabled = original_gate

        assert show_file_tracker._sink is None


class TestSinkEmission:
    """Frame payload delivered through the tracker sink."""

    @pytest.mark.asyncio
    async def test_emits_frame_with_active_request_id(self) -> None:
        """An open request on the thread supplies the frame request_id."""
        instance, output = runner()
        RUNNERS.append(instance)

        await instance._handle_message(initialize({"file_viewer": True}))
        instance.begin_request(42, "r1")
        await instance.show_file(42, FILE_PATH)
        await instance.drain_show_files()

        assert show_file_frames(output) == [
            {"type": "show_file", "request_id": "r1", "thread_id": 42, "path": FILE_PATH}
        ]

    @pytest.mark.asyncio
    async def test_falls_back_to_last_request_id(self) -> None:
        """A finished request's retained id correlates the frame."""
        instance, output = runner()
        RUNNERS.append(instance)

        await instance._handle_message(initialize({"file_viewer": True}))
        instance.begin_request(42, "r1")
        instance.end_request(42, "r1")
        await instance.show_file(42, FILE_PATH)
        await instance.drain_show_files()

        assert show_file_frames(output) == [
            {"type": "show_file", "request_id": "r1", "thread_id": 42, "path": FILE_PATH}
        ]

    @pytest.mark.asyncio
    async def test_unknown_thread_emits_null_request_id(self) -> None:
        """A thread that never ran a request sends request_id None."""
        instance, output = runner()
        RUNNERS.append(instance)

        await instance._handle_message(initialize({"file_viewer": True}))
        await instance.show_file(7, FILE_PATH)
        await instance.drain_show_files()

        assert show_file_frames(output) == [
            {"type": "show_file", "request_id": None, "thread_id": 7, "path": FILE_PATH}
        ]

    @pytest.mark.asyncio
    async def test_disabled_runner_writes_nothing(self) -> None:
        """Without the capability the sink is a no-op."""
        instance, output = runner()
        RUNNERS.append(instance)

        await instance._handle_message(initialize())
        await instance.show_file(42, FILE_PATH)
        await instance.drain_show_files()

        assert show_file_frames(output) == []

    @pytest.mark.asyncio
    async def test_tracker_round_trip_reports_delivery(self) -> None:
        """The tracker awaits the sink and reports success."""
        instance, output = runner()
        RUNNERS.append(instance)

        await instance._handle_message(initialize({"file_viewer": True}))
        instance.begin_request(42, "r1")

        assert await show_file_tracker.show_file(42, FILE_PATH) is True
        await instance.drain_show_files()

        assert show_file_frames(output) == [
            {"type": "show_file", "request_id": "r1", "thread_id": 42, "path": FILE_PATH}
        ]


class TestInterfaceWiring:
    """The session interface carries the negotiated capability."""

    @pytest.mark.asyncio
    async def test_interface_exposes_capability(self) -> None:
        """StdioInterface.supports_file_viewer mirrors the handshake flag."""
        for capability, expected in (({"file_viewer": True}, True), (None, False)):
            instance, output = runner()
            RUNNERS.append(instance)
            seen: list[bool] = []

            async def fake_prompt(interface: StdioInterface) -> None:
                seen.append(interface.supports_file_viewer)
                await interface.send_message("answer")

            with patch("chibi.interfaces.stdio_runner.handle_user_prompt", fake_prompt):
                await instance._handle_message(initialize(capability))
                await instance._handle_message(
                    {
                        "type": "request",
                        "request_id": "r1",
                        "thread_id": 42,
                        "prompt": "hi",
                        "workspace_root": "/tmp",
                        "active_file": None,
                        "selection": None,
                        "cursor_position": None,
                        "language_id": None,
                    }
                )
                for _ in range(300):
                    if any(frame.get("type") == "result" for frame in output):
                        break
                    await asyncio.sleep(0.01)

            assert seen == [expected]
