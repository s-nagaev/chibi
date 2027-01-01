"""Deterministic IDE JSONL contract coverage."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

import chibi.config  # noqa: F401
from chibi.interfaces.stdio_runner import PROTOCOL_VERSION, StdioRunner
from chibi.schemas.app import ModelChangeSchema

FIXTURES = Path(__file__).parents[1] / "fixtures" / "ide_protocol"
MODELS = [
    ModelChangeSchema(provider="openai", name="gpt-example", display_name="🟢 GPT-Example", image_generation=False),
    ModelChangeSchema(provider="alibaba", name="qwen-fake", display_name="Qwen-Fake", image_generation=False),
]
# Deterministic subagent instance id shared by the subagent fixture and the
# tool-event fixture (the production value is a uuid4 hex digest).
SUBAGENT_ID = "5f0d6c1e4b8a4c2f8e7d3a1b9c0d2e4f"
_gate: asyncio.Event | None = None


async def fake_prompt(interface: Any) -> None:
    """Return the canonical fake-provider answer."""
    interface.response_model = "gpt-example"
    interface.response_provider = "openai"
    if _gate is not None:
        await _gate.wait()
    await interface.send_message("This function `foo` returns the integer `42`.")


async def fake_reset(interface: Any) -> None:
    """Return a deterministic reset answer."""
    await interface.send_message("Done!")


STREAMING_HEAD = "Streaming chunk. " * 36
STREAMING_TAIL = " Final tail."


async def fake_streaming_session_prompt(interface: Any) -> None:
    """Emit deterministic live chunks before the canonical answer."""
    interface.response_model = "gpt-example"
    interface.response_provider = "openai"
    await interface.send_delta(STREAMING_HEAD)
    await interface.send_delta(STREAMING_TAIL)
    await interface.send_message("This function `foo` returns the integer `42`.")


async def fake_imagine(prompt: str, interface: Any) -> None:
    """Return a deterministic image reference."""
    await interface.send_images(["fake_image_url.png"])


async def fake_models(user_id: int, thread_id: int = 0, **kwargs: Any) -> list[ModelChangeSchema]:
    """Return fake provider models."""
    return MODELS


async def fake_select(interface: Any, model: ModelChangeSchema) -> None:
    """Accept a fake model selection."""


async def fake_info(user_id: int) -> str:
    """Return deterministic user information."""
    return "Fake user info for testing"


def patches(gate: asyncio.Event | None = None) -> list[Any]:
    """Patch orchestration boundaries with deterministic fakes."""
    global _gate
    _gate = gate
    return [
        patch("chibi.interfaces.stdio_runner.handle_user_prompt", fake_prompt),
        patch("chibi.interfaces.stdio_runner.handle_reset", fake_reset),
        patch("chibi.interfaces.stdio_runner.handle_image_generation", fake_imagine),
        patch("chibi.interfaces.stdio_runner.get_models_available", fake_models),
        patch("chibi.interfaces.stdio_runner.set_active_model", fake_select),
        patch("chibi.interfaces.stdio_runner.get_info", fake_info),
    ]


def fixture(name: str) -> list[dict[str, Any]]:
    """Load JSONL fixture records."""
    return [json.loads(line) for line in (FIXTURES / name).read_text().splitlines() if line.strip()]


class OutputRecorder:
    """Capture protocol frames through an async callable."""

    def __init__(self) -> None:
        """Initialize empty captured output."""
        self.frames: list[dict[str, Any]] = []

    async def __call__(self, message: dict[str, Any]) -> None:
        """Capture one protocol frame.

        Args:
            message: Emitted JSON-compatible protocol frame.
        """
        self.frames.append(message)


def runner() -> tuple[StdioRunner, list[dict[str, Any]]]:
    """Create a runner with captured protocol output.

    The recorder replaces ``_write_line`` so both regular writes and
    agent_event emissions (which bypass ``_write`` on purpose) are captured.

    Returns:
        The runner and its mutable captured-frame list.
    """
    instance = StdioRunner()
    recorder = OutputRecorder()
    instance.__dict__["_write_line"] = recorder
    return instance, recorder.frames


async def wait_for(output: list[dict[str, Any]], request_id: str, frame_type: str) -> None:
    """Wait until a correlated frame is emitted."""
    for _ in range(200):
        if any(
            frame.get("request_id") == request_id and (frame["type"] == frame_type or frame.get("state") == frame_type)
            for frame in output
        ):
            return
        await asyncio.sleep(0.01)
    raise AssertionError(f"Missing {frame_type} for {request_id}: {output}")


def terminal_index(output: list[dict[str, Any]], request_id: str) -> int:
    """Return the index of the terminal frame of a request.

    Args:
        output: Captured frame list.
        request_id: Request whose terminal frame is located.

    Returns:
        The index of the result or error frame.

    Raises:
        AssertionError: When no terminal frame exists for the request.
    """
    for index, frame in enumerate(output):
        if frame.get("request_id") == request_id and frame.get("type") in ("result", "error"):
            return index
    raise AssertionError(f"No terminal frame for {request_id}: {output}")


def request(request_id: str, thread_id: int, prompt: str = "hello") -> dict[str, Any]:
    """Build a valid request."""
    return {
        "type": "request",
        "request_id": request_id,
        "thread_id": thread_id,
        "prompt": prompt,
        "workspace_root": "/tmp",
        "active_file": None,
        "selection": None,
        "cursor_position": None,
        "language_id": None,
    }


@pytest.mark.asyncio
async def test_canonical_session_output() -> None:
    """Replay the canonical session and compare every frame."""
    gate = asyncio.Event()
    gate.set()
    active = patches(gate)
    for item in active:
        item.start()
    try:
        instance, output = runner()
        for message in fixture("valid_session_input.jsonl"):
            await instance._handle_message(message)
        await wait_for(output, "01HXY9K1ABCDEFGH", "result")
        assert output == fixture("valid_session_output.jsonl")
    finally:
        for item in active:
            item.stop()


@pytest.mark.asyncio
async def test_canonical_streaming_session_output() -> None:
    """Replay the canonical streaming session and compare every frame."""
    active: list[Any] = [
        patch("chibi.interfaces.stdio_runner.handle_user_prompt", fake_streaming_session_prompt),
        patch("chibi.interfaces.stdio_runner.handle_reset", fake_reset),
        patch("chibi.interfaces.stdio_runner.handle_image_generation", fake_imagine),
        patch("chibi.interfaces.stdio_runner.get_models_available", fake_models),
        patch("chibi.interfaces.stdio_runner.set_active_model", fake_select),
        patch("chibi.interfaces.stdio_runner.get_info", fake_info),
    ]
    for item in active:
        item.start()
    try:
        instance, output = runner()
        for message in fixture("valid_streaming_session_input.jsonl"):
            await instance._handle_message(message)
        await wait_for(output, "01HXY9K4STREAM01", "result")
        await instance.drain_deltas()
        assert output == fixture("valid_streaming_session_output.jsonl")
        request_id = "01HXY9K4STREAM01"
        delta_frames = [frame for frame in output if frame.get("type") == "delta"]
        assert [frame["text"] for frame in delta_frames] == [STREAMING_HEAD, STREAMING_TAIL]
        assert all(frame["request_id"] == request_id and frame["thread_id"] == 3 for frame in delta_frames)
        terminal = terminal_index(output, request_id)
        assert output.index(delta_frames[0]) < terminal and output.index(delta_frames[1]) < terminal
    finally:
        for item in active:
            item.stop()


@pytest.mark.asyncio
async def test_canonical_cancel_and_shutdown_outputs() -> None:
    """Compare canonical cancellation and shutdown frames."""
    gate = asyncio.Event()
    active = patches(gate)
    for item in active:
        item.start()
    try:
        instance, output = runner()
        cancel_input = fixture("valid_cancel_input.jsonl")
        await instance._handle_message(cancel_input[0])
        await instance._handle_message(cancel_input[1])
        await wait_for(output, "01HXY9K2CANCELL0", "status")
        await instance._handle_message(cancel_input[2])
        await wait_for(output, "01HXY9K2CANCELL0", "error")
        assert output == fixture("valid_cancel_output.jsonl")
        second, second_output = runner()
        for message in fixture("valid_shutdown_input.jsonl"):
            await second._handle_message(message)
        assert second_output == fixture("valid_shutdown_output.jsonl")
    finally:
        gate.set()
        for item in active:
            item.stop()


@pytest.mark.asyncio
async def test_initialize_persists_and_logs_client_identity() -> None:
    """Persist standard client identity and emit the handshake observability event."""
    instance, output = runner()
    with patch("chibi.interfaces.stdio_runner.logger.info") as log_info:
        await instance._handle_message(
            {
                "type": "initialize",
                "protocol_version": PROTOCOL_VERSION,
                "client": {"name": "chibi-vscode", "version": "0.1.0"},
            }
        )

    assert instance.client_name == "chibi-vscode"
    assert instance.client_version == "0.1.0"
    assert output[0]["type"] == "ready"
    log_info.assert_called_once_with(
        "client_handshake name={} version={} protocol_version={}",
        "chibi-vscode",
        "0.1.0",
        PROTOCOL_VERSION,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("client", [None, "invalid", {"name": 123, "version": []}])
async def test_initialize_handles_missing_or_malformed_client_identity(client: Any) -> None:
    """Accept absent or malformed client identity and log unknown values."""
    instance, output = runner()
    message: dict[str, Any] = {"type": "initialize", "protocol_version": PROTOCOL_VERSION}
    if client is not None:
        message["client"] = client

    with patch("chibi.interfaces.stdio_runner.logger.info") as log_info:
        await instance._handle_message(message)

    assert instance.client_name is None
    assert instance.client_version is None
    assert output[0]["type"] == "ready"
    log_info.assert_called_once_with(
        "client_handshake name={} version={} protocol_version={}",
        "<unknown>",
        "<unknown>",
        PROTOCOL_VERSION,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("case", fixture("invalid_cases.jsonl"), ids=lambda value: value["name"])
async def test_invalid_cases_match_canonical(case: dict[str, Any]) -> None:
    """Compare each invalid-case output fixture exactly."""
    active = patches()
    for item in active:
        item.start()
    try:
        instance, output = runner()
        for message in case["setup"]:
            await instance._handle_message(message)
        raw = case["input"]
        if isinstance(raw, str):
            await instance._error("malformed_request", "Malformed request.")
        else:
            await instance._handle_message(raw)
        assert output == case["expected_output"]
    finally:
        for item in active:
            item.stop()


@pytest.mark.asyncio
async def test_selection_schema_rejects_nested_shape() -> None:
    """Nested {start:{line,character}, end:{line,character}, text} is rejected."""
    instance, output = runner()
    await instance._handle_message({"type": "initialize", "protocol_version": PROTOCOL_VERSION})
    nested_selection = {
        "type": "request",
        "request_id": "nested-sel-test",
        "thread_id": 1,
        "prompt": "hello",
        "workspace_root": "/tmp",
        "active_file": None,
        "selection": {"start": {"line": 10, "character": 0}, "end": {"line": 15, "character": 12}, "text": "foo"},
        "cursor_position": None,
        "language_id": None,
    }
    await instance._handle_message(nested_selection)
    assert any(
        frame.get("code") == "malformed_request" and frame.get("request_id") == "nested-sel-test" for frame in output
    ), f"Expected malformed_request for nested selection, got: {output}"


@pytest.mark.asyncio
async def test_selection_schema_accepts_flat_shape() -> None:
    """Flat {start_line, end_line, text} is accepted; optional start_character/end_character tolerated."""
    gate = asyncio.Event()
    gate.set()
    active = patches(gate)
    for item in active:
        item.start()
    try:
        instance, output = runner()
        await instance._handle_message({"type": "initialize", "protocol_version": PROTOCOL_VERSION})
        flat_selection = {
            "type": "request",
            "request_id": "flat-sel-test",
            "thread_id": 1,
            "prompt": "hello",
            "workspace_root": "/tmp",
            "active_file": None,
            "selection": {"start_line": 10, "end_line": 15, "text": "foo"},
            "cursor_position": None,
            "language_id": None,
        }
        await instance._handle_message(flat_selection)
        await wait_for(output, "flat-sel-test", "result")
        assert any(frame.get("request_id") == "flat-sel-test" and frame["type"] == "result" for frame in output), (
            f"Expected result for flat selection, got: {output}"
        )
    finally:
        for item in active:
            item.stop()


@pytest.mark.asyncio
async def test_selection_schema_accepts_flat_shape_with_optional_chars() -> None:
    """Flat shape with optional start_character/end_character is accepted."""
    gate = asyncio.Event()
    gate.set()
    active = patches(gate)
    for item in active:
        item.start()
    try:
        instance, output = runner()
        await instance._handle_message({"type": "initialize", "protocol_version": PROTOCOL_VERSION})
        flat_with_chars = {
            "type": "request",
            "request_id": "flat-sel-chars-test",
            "thread_id": 1,
            "prompt": "hello",
            "workspace_root": "/tmp",
            "active_file": None,
            "selection": {"start_line": 10, "end_line": 15, "start_character": 4, "end_character": 12, "text": "foo"},
            "cursor_position": None,
            "language_id": None,
        }
        await instance._handle_message(flat_with_chars)
        await wait_for(output, "flat-sel-chars-test", "result")
        assert any(
            frame.get("request_id") == "flat-sel-chars-test" and frame["type"] == "result" for frame in output
        ), f"Expected result for flat selection with optional chars, got: {output}"
    finally:
        for item in active:
            item.stop()


@pytest.mark.asyncio
async def test_commands_and_thread_scheduling() -> None:
    """Exercise commands, same-thread locking, different-thread overlap, and cancellation."""
    gate = asyncio.Event()
    active = patches(gate)
    for item in active:
        item.start()
    try:
        instance, output = runner()
        await instance._handle_message({"type": "initialize", "protocol_version": PROTOCOL_VERSION})
        await instance._handle_message(request("model", 1, "/model"))
        await wait_for(output, "model", "result")
        assert (
            "GPT-Example"
            in next(frame for frame in output if frame.get("request_id") == "model" and frame["type"] == "result")[
                "content"
            ]
        )
        await instance._handle_message(request("first", 2, "one"))
        await instance._handle_message(request("second", 2, "two"))
        await instance._handle_message(request("parallel", 3, "three"))
        assert any(frame.get("request_id") == "second" and frame.get("state") == "queued" for frame in output)
        await wait_for(output, "parallel", "status")
        assert any(frame.get("request_id") == "parallel" and frame.get("state") == "running" for frame in output)
        await instance._handle_message({"type": "cancel", "request_id": "first"})
        await wait_for(output, "first", "error")
        gate.set()
        await wait_for(output, "second", "running")
    finally:
        gate.set()
        for item in active:
            item.stop()


@pytest.mark.asyncio
async def test_canonical_subagent_events_output() -> None:
    """Replay the canonical subagent lifecycle scenario and compare every frame."""
    from chibi.services.events.subagent_events import subagent_tracker

    async def subagent_prompt(interface: Any) -> None:
        """Emit one deterministic started/finished pair before answering."""
        interface.response_model = "gpt-example"
        interface.response_provider = "openai"
        subagent_tracker.subagent_started(interface.thread_id, "gpt-example", SUBAGENT_ID)
        await subagent_tracker.drain()
        subagent_tracker.subagent_finished(interface.thread_id, "gpt-example", SUBAGENT_ID)
        await subagent_tracker.drain()
        await interface.send_message("This function `foo` returns the integer `42`.")

    instance, output = runner()
    active: list[Any] = [
        patch("chibi.interfaces.stdio_runner.handle_user_prompt", subagent_prompt),
        patch("chibi.interfaces.stdio_runner.handle_reset", fake_reset),
        patch("chibi.interfaces.stdio_runner.handle_image_generation", fake_imagine),
        patch("chibi.interfaces.stdio_runner.get_models_available", fake_models),
        patch("chibi.interfaces.stdio_runner.set_active_model", fake_select),
        patch("chibi.interfaces.stdio_runner.get_info", fake_info),
    ]
    for item in active:
        item.start()
    try:
        for message in fixture("valid_subagent_events_input.jsonl"):
            await instance._handle_message(message)
        await wait_for(output, "01HXY9K3SUBAGENTX", "result")
        await instance.drain_subagent_events()
        assert output == fixture("valid_subagent_events_output.jsonl")
    finally:
        subagent_tracker.set_sink(None)
        for item in active:
            item.stop()


@pytest.mark.asyncio
async def test_canonical_tool_events_output() -> None:
    """Replay the canonical tool-event scenario and compare every frame.

    The fixture declares the `tool_events` and `subagents` opt-ins: a
    foreground `read_file` call brackets its `tool_event` pair, and the
    delegation that follows emits an id-bearing `agent_event` pair (a
    background-default tool, so it emits no `tool_event` of its own).
    """
    from chibi.services.events.subagent_events import subagent_tracker
    from chibi.services.events.tool_events import tool_event_tracker

    async def tool_prompt(interface: Any) -> None:
        """Emit a deterministic tool-event pair and one id-bearing delegation."""
        interface.response_model = "gpt-example"
        interface.response_provider = "openai"
        await tool_event_tracker.tool_started(
            interface.thread_id, "read_file", {"file_path": "/tmp/notes.md"}, SUBAGENT_ID
        )
        await tool_event_tracker.tool_finished(
            interface.thread_id, "read_file", True, "# Notes\n\nThe deploy pipeline runs on tag push.", SUBAGENT_ID
        )
        subagent_tracker.subagent_started(interface.thread_id, "gpt-example", SUBAGENT_ID)
        await subagent_tracker.drain()
        subagent_tracker.subagent_finished(interface.thread_id, "gpt-example", SUBAGENT_ID)
        await subagent_tracker.drain()
        await interface.send_message("This function `foo` returns the integer `42`.")

    instance, output = runner()
    active: list[Any] = [
        patch("chibi.interfaces.stdio_runner.handle_user_prompt", tool_prompt),
        patch("chibi.interfaces.stdio_runner.handle_reset", fake_reset),
        patch("chibi.interfaces.stdio_runner.handle_image_generation", fake_imagine),
        patch("chibi.interfaces.stdio_runner.get_models_available", fake_models),
        patch("chibi.interfaces.stdio_runner.set_active_model", fake_select),
        patch("chibi.interfaces.stdio_runner.get_info", fake_info),
    ]
    for item in active:
        item.start()
    try:
        for message in fixture("valid_tool_events_input.jsonl"):
            await instance._handle_message(message)
        await wait_for(output, "01HXY9K7TOOLEVT", "result")
        await instance.drain_subagent_events()
        assert output == fixture("valid_tool_events_output.jsonl")
    finally:
        subagent_tracker.set_sink(None)
        tool_event_tracker.set_sink(None)
        for item in active:
            item.stop()


@pytest.mark.asyncio
async def test_stop_command_kills_running_request_and_answers() -> None:
    """/stop issued while a request runs kills it (cancelled error) and answers its own result."""
    gate = asyncio.Event()
    active = patches(gate)
    for item in active:
        item.start()
    try:
        instance, output = runner()
        await instance._handle_message({"type": "initialize", "protocol_version": PROTOCOL_VERSION})
        await instance._handle_message(request("running", 2, "one"))
        await wait_for(output, "running", "status")
        await instance._handle_message(request("stop", 2, "/stop"))
        await wait_for(output, "stop", "result")
        await wait_for(output, "running", "error")
        stop_result = next(frame for frame in output if frame.get("request_id") == "stop" and frame["type"] == "result")
        assert stop_result["content"] == "Everything stopped."
        killed_error = next(
            frame for frame in output if frame.get("request_id") == "running" and frame["type"] == "error"
        )
        assert killed_error["code"] == "cancelled"
    finally:
        gate.set()
        for item in active:
            item.stop()


@pytest.mark.asyncio
async def test_stop_command_when_idle_is_safe() -> None:
    """/stop with nothing running still answers its own result and emits no error frames."""
    active = patches(None)
    for item in active:
        item.start()
    try:
        instance, output = runner()
        await instance._handle_message({"type": "initialize", "protocol_version": PROTOCOL_VERSION})
        await instance._handle_message(request("stop", 2, "/stop"))
        await wait_for(output, "stop", "result")
        stop_result = next(frame for frame in output if frame.get("request_id") == "stop" and frame["type"] == "result")
        assert stop_result["content"] == "Everything stopped."
        assert not [frame for frame in output if frame["type"] == "error"]
    finally:
        for item in active:
            item.stop()


@pytest.mark.asyncio
async def test_unmatched_slash_prompt_goes_to_bot_as_plain_prompt() -> None:
    """A slash-prefixed prompt matching no command is handled as a plain user prompt."""
    gate = asyncio.Event()
    gate.set()
    active = patches(gate)
    for item in active:
        item.start()
    try:
        instance, output = runner()
        await instance._handle_message({"type": "initialize", "protocol_version": PROTOCOL_VERSION})
        await instance._handle_message(request("fallback", 2, "/definitely_not_a_command hello"))
        await wait_for(output, "fallback", "result")
        result = next(frame for frame in output if frame.get("request_id") == "fallback" and frame["type"] == "result")
        assert result["content"] == "This function `foo` returns the integer `42`."  # fake_prompt answered
        assert not [frame for frame in output if frame["type"] == "error"], f"Unexpected error frames: {output}"
    finally:
        for item in active:
            item.stop()
