"""Tests for the show_file tool and its event tracker."""

from __future__ import annotations

import importlib
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

import chibi.services.providers.tools.show as show_tool_module
from chibi.config import gpt_settings
from chibi.interfaces.subagent_interface import SubagentInterface
from chibi.services.events.show_file_events import ShowFileEventTracker, show_file_tracker
from chibi.services.providers.tools import RegisteredChibiTools
from chibi.services.providers.tools.exceptions import ToolException
from chibi.services.providers.tools.show import ShowFileTool

TOOL_MODULE = "chibi.services.providers.tools.show"


def _interface() -> MagicMock:
    """Build a deleting (normal) user interface for thread 42 of storage 99."""
    interface = MagicMock()
    interface.user_id = 1
    interface.storage_id = 99
    interface.thread_id = 42
    interface.delivers_to_user = True
    return interface


def _kwargs() -> dict[str, Any]:
    """Build a tool-invocation payload with a delivering interface."""
    return {"interface": _interface(), "user_id": 1, "caller_model": "caller-model"}


@pytest.fixture
def filesystem_access() -> Iterator[None]:
    """Enable the filesystem_access gate for the duration of a test."""
    original = gpt_settings.filesystem_access
    gpt_settings.filesystem_access = True
    yield
    gpt_settings.filesystem_access = original


@pytest.fixture
def bound_tracker() -> Iterator[AsyncMock]:
    """Bind a fake async sink to the global show-file tracker."""
    sink = AsyncMock()
    previous = show_file_tracker._sink
    show_file_tracker.set_sink(sink)
    yield sink
    show_file_tracker.set_sink(previous)


@pytest.fixture
def unbound_tracker() -> Iterator[None]:
    """Ensure the global show-file tracker has no sink bound."""
    previous = show_file_tracker._sink
    show_file_tracker.set_sink(None)
    yield
    show_file_tracker.set_sink(previous)


class TestRegistrationGate:
    """ShowFileTool registers only for clients that can render a file."""

    @pytest.fixture
    def restore_tool_registry(self) -> Iterator[None]:
        """Snapshot the tool registry around a reload of the show module."""
        snapshot = dict(RegisteredChibiTools.tools_map)
        yield
        importlib.reload(show_tool_module)
        RegisteredChibiTools.tools_map.clear()
        RegisteredChibiTools.tools_map.update(snapshot)

    @pytest.mark.usefixtures("restore_tool_registry")
    @pytest.mark.parametrize("client", ["tui", "vscode", "pycharm", "neovim"])
    def test_registers_for_stdio_clients(self, client: str) -> None:
        """Every stdio client gets the show_file tool."""
        RegisteredChibiTools.tools_map.pop("show_file", None)

        with patch("chibi.config.application_settings", SimpleNamespace(client=client)):
            reloaded = importlib.reload(show_tool_module)
            assert reloaded.ShowFileTool.register is True
            assert RegisteredChibiTools.tools_map["show_file"] is reloaded.ShowFileTool

    @pytest.mark.usefixtures("restore_tool_registry")
    @pytest.mark.parametrize("client", ["telegram", "terminal"])
    def test_excludes_non_viewer_clients(self, client: str) -> None:
        """The Telegram bot and the terminal REPL never register the tool."""
        RegisteredChibiTools.tools_map.pop("show_file", None)

        with patch("chibi.config.application_settings", SimpleNamespace(client=client)):
            reloaded = importlib.reload(show_tool_module)
            assert reloaded.ShowFileTool.register is False
            assert "show_file" not in RegisteredChibiTools.tools_map

    def test_stdio_clients_constant(self) -> None:
        """_STDIO_CLIENTS is defined in chibi.constants and reused by the tool module."""
        from chibi import constants

        assert constants._STDIO_CLIENTS == frozenset({"tui", "vscode", "pycharm", "neovim"})
        assert show_tool_module._STDIO_CLIENTS is constants._STDIO_CLIENTS


class TestSchemaAndFlags:
    """The tool is foreground only and exposes a required path parameter."""

    def test_flags(self) -> None:
        """The tool never runs in the background."""
        assert ShowFileTool.run_in_background_by_default is False
        assert ShowFileTool.allow_model_to_change_background_mode is False
        assert ShowFileTool.name == "show_file"

    def test_registry_entry(self) -> None:
        """Registering the tool puts it into the registry under its name."""
        snapshot = dict(RegisteredChibiTools.tools_map)
        try:
            RegisteredChibiTools.register(ShowFileTool)
            assert RegisteredChibiTools.tools_map.get("show_file") is ShowFileTool
        finally:
            RegisteredChibiTools.tools_map.clear()
            RegisteredChibiTools.tools_map.update(snapshot)

    def test_parameters(self) -> None:
        """The schema has a required path string parameter."""
        parameters = cast(dict, ShowFileTool.definition["function"]["parameters"])
        properties = cast(dict, parameters["properties"])
        assert set(properties) == {"path"}
        assert properties["path"]["type"] == "string"
        assert parameters["required"] == ["path"]

    def test_description_wording(self) -> None:
        """The description explains that it opens an existing file for demonstration."""
        description = ShowFileTool.definition["function"]["description"]
        assert "existing file" in description
        assert "file viewer" in description
        assert "nothing is created or modified" in description


class TestShowFileHandler:
    """The handler resolves the path, awaits the tracker and reports the result."""

    async def test_success_via_fake_sink(
        self, tmp_path: Path, filesystem_access: None, bound_tracker: AsyncMock
    ) -> None:
        """A bound sink receives the resolved path and the handler reports it."""
        target = tmp_path / "report.md"
        target.write_text("hello")

        result = await ShowFileTool.function(path=str(target), **_kwargs())

        assert result == {"detail": "Opened report.md in the file viewer.", "path": str(target.resolve())}
        bound_tracker.show_file.assert_awaited_once_with(42, str(target.resolve()))

    async def test_missing_file_raises(self, tmp_path: Path, filesystem_access: None, bound_tracker: AsyncMock) -> None:
        """A path that is not an existing file raises ToolException."""
        missing = tmp_path / "nope.md"

        with pytest.raises(ToolException, match="File not found"):
            await ShowFileTool.function(path=str(missing), **_kwargs())

        bound_tracker.show_file.assert_not_awaited()

    async def test_empty_path_raises(self, filesystem_access: None, bound_tracker: AsyncMock) -> None:
        """An empty path is rejected before it can resolve to the cwd."""
        with pytest.raises(ToolException, match="cannot be empty"):
            await ShowFileTool.function(path="   ", **_kwargs())

        bound_tracker.show_file.assert_not_awaited()

    @pytest.mark.usefixtures("unbound_tracker")
    async def test_no_sink_raises(self, tmp_path: Path, filesystem_access: None) -> None:
        """Without a bound sink the handler reports that the client cannot display files."""
        target = tmp_path / "report.md"
        target.write_text("hello")

        with pytest.raises(ToolException, match="The connected client cannot display files."):
            await ShowFileTool.function(path=str(target), **_kwargs())

    async def test_write_failure_raises(
        self, tmp_path: Path, filesystem_access: None, bound_tracker: AsyncMock
    ) -> None:
        """A sink write that raises turns into the same clear client error."""
        target = tmp_path / "report.md"
        target.write_text("hello")
        bound_tracker.show_file.side_effect = RuntimeError("broken pipe")

        with pytest.raises(ToolException, match="The connected client cannot display files."):
            await ShowFileTool.function(path=str(target), **_kwargs())

    async def test_non_delivering_interface_raises(
        self, tmp_path: Path, filesystem_access: None, bound_tracker: AsyncMock
    ) -> None:
        """A sub-agent style interface is rejected before any path work."""
        target = tmp_path / "report.md"
        target.write_text("hello")
        kwargs: dict[str, Any] = {
            "interface": SubagentInterface(user_id=1, storage_id=99, thread_id=42),
            "user_id": 1,
            "caller_model": "caller-model",
        }

        with pytest.raises(ToolException, match="parent-only"):
            await ShowFileTool.function(path=str(target), **kwargs)

        bound_tracker.show_file.assert_not_awaited()


class TestTrackerContract:
    """The tracker is async end to end and only the bound sink may release it."""

    async def test_show_file_returns_true_on_success(self) -> None:
        """A successful awaited write returns True."""
        tracker = ShowFileEventTracker()
        sink = AsyncMock()
        tracker.set_sink(sink)

        assert await tracker.show_file(7, "/tmp/file.txt") is True
        sink.show_file.assert_awaited_once_with(7, "/tmp/file.txt")

    async def test_show_file_returns_false_without_sink(self) -> None:
        """No sink means a quiet False."""
        tracker = ShowFileEventTracker()
        tracker.set_sink(None)

        assert await tracker.show_file(7, "/tmp/file.txt") is False

    async def test_show_file_returns_false_on_write_error(self) -> None:
        """A raising write is swallowed after logging and yields False."""
        tracker = ShowFileEventTracker()
        sink = AsyncMock()
        sink.show_file.side_effect = RuntimeError("closed")
        tracker.set_sink(sink)

        assert await tracker.show_file(7, "/tmp/file.txt") is False

    def test_release_only_by_bound_sink(self) -> None:
        """A foreign sink cannot clear the slot."""
        tracker = ShowFileEventTracker()
        bound = AsyncMock()
        foreign = AsyncMock()
        tracker.set_sink(bound)

        tracker.release(foreign)
        assert tracker._sink is bound

        tracker.release(bound)
        assert tracker._sink is None
