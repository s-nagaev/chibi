"""ListSubagentsTool and KillSubagentTool: thread scoping, outcomes and gating."""

from __future__ import annotations

import asyncio
import importlib
import time
from typing import Any
from unittest.mock import Mock, patch

import pytest

import chibi.config  # noqa: F401
import chibi.services.providers.tools.subagent_control as subagent_control_module
from chibi.config import gpt_settings
from chibi.interfaces.subagent_interface import SubagentInterface
from chibi.services.providers.tools.exceptions import ToolException
from chibi.services.providers.tools.subagent_control import KillSubagentTool, ListSubagentsTool
from chibi.services.providers.tools.tool import RegisteredChibiTools
from chibi.services.subagent_registry import SubagentRecord, make_prompt_preview, subagent_registry

LEFTOVER_TASKS: list[asyncio.Task[Any]] = []


async def hanging_coro() -> None:
    """Coroutine that never finishes on its own."""
    await asyncio.sleep(30)
    raise AssertionError("unreachable")  # pragma: no cover


async def finished_coro() -> None:
    """Coroutine that completes on the first loop iteration."""
    await asyncio.sleep(0)


async def slow_cleanup_coro() -> None:
    """Coroutine whose cancellation cleanup takes measurable time."""
    try:
        await asyncio.sleep(30)
    except asyncio.CancelledError:
        await asyncio.sleep(0.05)
        raise


def make_interface(storage_id: int = 99, thread_id: int = 42) -> Mock:
    """Build a delivering interface mock for the given session identity.

    Args:
        storage_id: Session storage id the interface reports.
        thread_id: Session thread id the interface reports.

    Returns:
        A mock passing ``require_delivering_interface`` and ``resolve_session_context``.
    """
    interface = Mock()
    interface.delivers_to_user = True
    interface.storage_id = storage_id
    interface.thread_id = thread_id
    return interface


def tool_kwargs(**overrides: Any) -> dict[str, Any]:
    """Build a tool-invocation payload targeting thread 42 of storage 99.

    Args:
        overrides: Values replacing the defaults.

    Returns:
        The kwargs payload for the tool ``function`` calls.
    """
    kwargs: dict[str, Any] = {
        "user_id": 1,
        "caller_model": "caller-model",
        "caller_provider": "caller-provider",
        "interface": make_interface(),
    }
    kwargs.update(overrides)
    return kwargs


def register_record(
    subagent_id: str,
    task: asyncio.Task[Any],
    *,
    storage_id: int = 99,
    thread_id: int = 42,
    model_name: str = "glm-5.3-flash",
    subagent_name: str = "worker",
) -> SubagentRecord:
    """Build and register a record backed by the given task.

    Args:
        subagent_id: Identifier of the delegation.
        task: Cancellable task backing the record.
        storage_id: Session storage id of the owning thread.
        thread_id: Session thread id of the owning thread.
        model_name: Model label stored on the record.
        subagent_name: Human-readable name stored on the record.

    Returns:
        The registered record.
    """
    record = SubagentRecord(
        subagent_id=subagent_id,
        user_id=1,
        storage_id=storage_id,
        thread_id=thread_id,
        provider_name="Melious",
        model_name=model_name,
        subagent_name=subagent_name,
        prompt_preview=make_prompt_preview("check the\nflaky report"),
        task=task,
        started_at=time.time(),
    )
    subagent_registry.register(record)
    return record


async def seed_record(
    subagent_id: str,
    *,
    storage_id: int = 99,
    thread_id: int = 42,
    finished: bool = False,
    model_name: str = "glm-5.3-flash",
    subagent_name: str = "worker",
) -> SubagentRecord:
    """Register a record backed by a real task.

    Args:
        subagent_id: Identifier of the delegation.
        storage_id: Session storage id of the owning thread.
        thread_id: Session thread id of the owning thread.
        finished: When True, the backing task completes immediately.
        model_name: Model label stored on the record.
        subagent_name: Human-readable name stored on the record.

    Returns:
        The registered record.
    """
    coro = finished_coro() if finished else hanging_coro()
    task = asyncio.create_task(coro)
    if not finished:
        LEFTOVER_TASKS.append(task)
    if finished:
        await task
    return register_record(
        subagent_id,
        task,
        storage_id=storage_id,
        thread_id=thread_id,
        model_name=model_name,
        subagent_name=subagent_name,
    )


@pytest.fixture(autouse=True)
def clean_registry() -> Any:
    """Reset the registry singleton and cancel leftover tasks around a test."""
    subagent_registry._records.clear()
    LEFTOVER_TASKS.clear()
    yield
    for task in LEFTOVER_TASKS:
        task.cancel()
    LEFTOVER_TASKS.clear()
    subagent_registry._records.clear()


class TestListSubagents:
    """Thread-scoped listing of running subagents."""

    async def test_lists_only_current_thread_records(self) -> None:
        """Subagents of other threads are invisible in the listing."""
        await seed_record("mine", thread_id=42)
        await seed_record("theirs", thread_id=43)

        result = await ListSubagentsTool.function(**tool_kwargs())

        assert "mine" in result["response"]
        assert "theirs" not in result["response"]

    async def test_empty_thread_gets_clear_message(self) -> None:
        """A thread without running subagents gets a dedicated empty message."""
        result = await ListSubagentsTool.function(**tool_kwargs())

        assert result == {"response": "No running subagents in this thread."}

    async def test_output_contains_record_fields_without_task_exposure(self) -> None:
        """The listing carries id/model/provider/name/start time/prompt, never the task."""
        record = await seed_record("sa-1")

        result = await ListSubagentsTool.function(**tool_kwargs())
        response = result["response"]

        assert "sa-1" in response
        assert "glm-5.3-flash" in response
        assert "Melious" in response
        assert "worker" in response
        assert "UTC" in response
        assert "check the flaky report" in response
        assert repr(record.task) not in response
        assert "Task" not in response

    async def test_detached_interface_is_rejected(self) -> None:
        """A subagent's detached interface cannot enumerate its siblings."""
        interface = SubagentInterface(user_id=1, storage_id=99, thread_id=42)

        with pytest.raises(ToolException, match="parent-only"):
            await ListSubagentsTool.function(**tool_kwargs(interface=interface))


class TestKillSubagent:
    """Cancellation of one subagent by id, scoped to the calling thread."""

    @pytest.mark.parametrize("missing", [None, "", "   "])
    async def test_missing_subagent_id_raises(self, missing: str | None) -> None:
        """A missing or blank subagent_id is a model-facing error."""
        with pytest.raises(ToolException, match="subagent_id argument is required"):
            await KillSubagentTool.function(subagent_id=missing, **tool_kwargs())

    async def test_kill_cancels_live_task_and_reports_killed(self) -> None:
        """A live subagent is cancelled, unregistered and reported as cancelled."""
        record = await seed_record("sa-1")

        result = await KillSubagentTool.function(subagent_id="sa-1", **tool_kwargs())
        for _ in range(10):
            await asyncio.sleep(0)

        assert result == {"response": "Subagent sa-1 (glm-5.3-flash) was cancelled."}
        assert subagent_registry.list_for_thread(99, 42) == []
        assert record.task.cancelled() is True

    async def test_kill_already_finished_reports_distinct_message(self) -> None:
        """An already-completed subagent gets its own outcome message."""
        await seed_record("sa-1", finished=True)

        result = await KillSubagentTool.function(subagent_id="sa-1", **tool_kwargs())

        assert result == {"response": "Subagent sa-1 had already finished."}
        assert subagent_registry.list_for_thread(99, 42) == []

    async def test_kill_unknown_id_reports_not_found(self) -> None:
        """An unknown id is reported as absent from the thread."""
        result = await KillSubagentTool.function(subagent_id="ghost", **tool_kwargs())

        assert result == {"response": "No running subagent with id ghost in this thread."}

    async def test_foreign_thread_id_reads_as_not_found(self) -> None:
        """A foreign thread's id is indistinguishable from an unknown one."""
        record = await seed_record("sa-1", thread_id=43)
        interface = make_interface(thread_id=42)

        result = await KillSubagentTool.function(subagent_id="sa-1", **tool_kwargs(interface=interface))

        assert result == {"response": "No running subagent with id sa-1 in this thread."}
        assert subagent_registry.get_for_thread(99, 43, "sa-1") is record
        assert record.task.cancelled() is False

    async def test_kill_never_awaits_the_cancelled_task(self) -> None:
        """The tool returns while the killed subagent is still cleaning up."""
        slow_task = asyncio.create_task(slow_cleanup_coro())
        LEFTOVER_TASKS.append(slow_task)
        register_record("sa-1", slow_task)

        result = await KillSubagentTool.function(subagent_id="sa-1", **tool_kwargs())

        assert result["response"] == "Subagent sa-1 (glm-5.3-flash) was cancelled."
        assert slow_task.done() is False
        for _ in range(100):
            if slow_task.done():
                break
            await asyncio.sleep(0.01)
        assert slow_task.cancelled() is True


class TestRegistrationGate:
    """Both tools register only when delegation is allowed."""

    @pytest.fixture()
    def restore_tool_registry(self) -> Any:
        """Snapshot the tool registry and the subagent-control module around a reload."""
        snapshot = dict(RegisteredChibiTools.tools_map)
        yield
        importlib.reload(subagent_control_module)
        RegisteredChibiTools.tools_map.clear()
        RegisteredChibiTools.tools_map.update(snapshot)

    @pytest.mark.usefixtures("restore_tool_registry")
    def test_tools_register_when_delegation_allowed(self) -> None:
        """With delegation on, both tools are registered under their names."""
        with patch.object(gpt_settings, "allow_delegation", True):
            reloaded = importlib.reload(subagent_control_module)

            assert reloaded.ListSubagentsTool.register is True
            assert RegisteredChibiTools.tools_map["list_subagents"] is reloaded.ListSubagentsTool
            assert reloaded.KillSubagentTool.register is True
            assert RegisteredChibiTools.tools_map["kill_subagent"] is reloaded.KillSubagentTool

    @pytest.mark.usefixtures("restore_tool_registry")
    def test_tools_not_registered_when_delegation_disabled(self) -> None:
        """With delegation off, neither tool reaches the registry."""
        RegisteredChibiTools.tools_map.pop("list_subagents", None)
        RegisteredChibiTools.tools_map.pop("kill_subagent", None)

        with patch.object(gpt_settings, "allow_delegation", False):
            reloaded = importlib.reload(subagent_control_module)

            assert reloaded.ListSubagentsTool.register is False
            assert reloaded.KillSubagentTool.register is False
            assert "list_subagents" not in RegisteredChibiTools.tools_map
            assert "kill_subagent" not in RegisteredChibiTools.tools_map
