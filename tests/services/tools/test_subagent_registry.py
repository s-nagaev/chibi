"""SubagentRegistry lifecycle, prompt previews and the kill outcome contract."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Iterator
from typing import Any

import pytest

from chibi.services.subagent_registry import (
    PROMPT_PREVIEW_LIMIT,
    KillOutcome,
    SubagentRecord,
    SubagentRegistry,
    make_prompt_preview,
    subagent_registry,
)

CLEANUP_TASKS: list[asyncio.Task[Any]] = []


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


def track(task: asyncio.Task[Any]) -> asyncio.Task[Any]:
    """Register a task for cancellation in the cleanup fixture.

    Args:
        task: The task spawned by a test.

    Returns:
        The same task, for call chaining.
    """
    CLEANUP_TASKS.append(task)
    return task


def make_record(
    subagent_id: str = "sa-1",
    *,
    storage_id: int = 99,
    thread_id: int = 42,
    task: asyncio.Task[Any] | None = None,
) -> SubagentRecord:
    """Build a record with defaults targeting thread 42 of storage 99.

    Args:
        subagent_id: Identifier of the delegation.
        storage_id: Session storage id of the owning thread.
        thread_id: Session thread id of the owning thread.
        task: Cancellable task; defaults to a fresh hanging task.

    Returns:
        The record ready for registration.
    """
    if task is None:
        task = track(asyncio.create_task(hanging_coro()))
    return SubagentRecord(
        subagent_id=subagent_id,
        user_id=1,
        storage_id=storage_id,
        thread_id=thread_id,
        provider_name="Melious",
        model_name="glm-5.3-flash",
        subagent_name="worker",
        prompt_preview=make_prompt_preview("do the thing"),
        task=task,
        started_at=time.time(),
    )


@pytest.fixture(autouse=True)
def clean_registry() -> Iterator[None]:
    """Reset the singleton registry and cancel leftover tasks around a test."""
    subagent_registry._records.clear()
    CLEANUP_TASKS.clear()
    yield
    for task in CLEANUP_TASKS:
        task.cancel()
    CLEANUP_TASKS.clear()
    subagent_registry._records.clear()


class TestMakePromptPreview:
    """Single-line, length-capped delegation prompt previews."""

    def test_newlines_and_whitespace_collapse(self) -> None:
        """Newlines, tabs and whitespace runs collapse to single spaces."""
        preview = make_prompt_preview("line one\n\nline two\ttabbed   spaces")

        assert preview == "line one line two tabbed spaces"

    def test_truncated_to_limit(self) -> None:
        """A long prompt is truncated to exactly PROMPT_PREVIEW_LIMIT characters."""
        preview = make_prompt_preview("x" * 300)

        assert PROMPT_PREVIEW_LIMIT == 150
        assert preview == "x" * PROMPT_PREVIEW_LIMIT

    def test_multiline_long_prompt_stays_single_line(self) -> None:
        """Collapsing happens before truncation, so the preview has no newlines."""
        prompt = "\n".join(f"word-{index} " for index in range(80))
        preview = make_prompt_preview(prompt)

        assert len(preview) == PROMPT_PREVIEW_LIMIT
        assert "\n" not in preview


class TestRegistryLifecycle:
    """Registration, thread-scoped listing and tolerant unregistration."""

    async def test_register_then_visible_in_list_for_thread(self) -> None:
        """A registered record is returned by the owning thread's listing."""
        record = make_record()
        subagent_registry.register(record)

        assert subagent_registry.list_for_thread(99, 42) == [record]

    async def test_list_scopes_by_thread_identity(self) -> None:
        """Only the records of the requested (storage_id, thread_id) pair show up."""
        first = make_record("sa-1")
        second = make_record("sa-2", thread_id=43)
        subagent_registry.register(first)
        subagent_registry.register(second)

        assert subagent_registry.list_for_thread(99, 42) == [first]
        assert subagent_registry.list_for_thread(99, 43) == [second]
        assert subagent_registry.list_for_thread(98, 42) == []

    async def test_unregister_removes_record(self) -> None:
        """Unregistration removes the record from the registry."""
        subagent_registry.register(make_record())

        subagent_registry.unregister("sa-1")

        assert subagent_registry.list_for_thread(99, 42) == []

    async def test_unregister_unknown_id_is_tolerant(self) -> None:
        """Unregistering an unknown (or already removed) id never raises."""
        subagent_registry.unregister("never-registered")

        subagent_registry.register(make_record())
        subagent_registry.unregister("sa-1")
        subagent_registry.unregister("sa-1")

        assert subagent_registry.list_for_thread(99, 42) == []

    async def test_get_for_thread_rejects_foreign_and_unknown_ids(self) -> None:
        """A record of another thread or an unknown id resolves to None."""
        record = make_record("sa-1", thread_id=43)
        subagent_registry.register(record)

        assert subagent_registry.get_for_thread(99, 42, "sa-1") is None
        assert subagent_registry.get_for_thread(99, 43, "unknown") is None
        assert subagent_registry.get_for_thread(99, 43, "sa-1") is record


class TestKill:
    """The three-outcome kill contract, double-kill and thread scoping."""

    async def test_kill_cancels_live_task(self) -> None:
        """Killing a live subagent cancels its task and unregisters it."""
        task = track(asyncio.create_task(hanging_coro()))
        subagent_registry.register(make_record("sa-1", task=task))

        outcome = subagent_registry.kill(storage_id=99, thread_id=42, subagent_id="sa-1")
        for _ in range(10):
            await asyncio.sleep(0)

        assert outcome is KillOutcome.KILLED
        assert subagent_registry.list_for_thread(99, 42) == []
        assert task.cancelled() is True

    async def test_kill_already_finished(self) -> None:
        """A task that completed before the kill reports already_finished."""
        task = track(asyncio.create_task(finished_coro()))
        await task
        subagent_registry.register(make_record("sa-1", task=task))

        outcome = subagent_registry.kill(storage_id=99, thread_id=42, subagent_id="sa-1")

        assert outcome is KillOutcome.ALREADY_FINISHED
        assert subagent_registry.list_for_thread(99, 42) == []
        assert task.cancelled() is False

    async def test_kill_unknown_id_not_found(self) -> None:
        """Killing an id that was never registered reports not_found."""
        outcome = subagent_registry.kill(storage_id=99, thread_id=42, subagent_id="ghost")

        assert outcome is KillOutcome.NOT_FOUND

    async def test_double_kill_reports_not_found(self) -> None:
        """The second kill reads as not_found because the first unregistered the record."""
        task = track(asyncio.create_task(hanging_coro()))
        subagent_registry.register(make_record("sa-1", task=task))

        first = subagent_registry.kill(storage_id=99, thread_id=42, subagent_id="sa-1")
        second = subagent_registry.kill(storage_id=99, thread_id=42, subagent_id="sa-1")

        assert first is KillOutcome.KILLED
        assert second is KillOutcome.NOT_FOUND
        for _ in range(10):
            await asyncio.sleep(0)
        assert task.cancelled() is True

    async def test_foreign_thread_id_not_found_and_owner_record_intact(self) -> None:
        """A foreign thread neither kills the subagent nor sees its record."""
        record = make_record("sa-1")
        subagent_registry.register(record)

        outcome = subagent_registry.kill(storage_id=99, thread_id=43, subagent_id="sa-1")

        assert outcome is KillOutcome.NOT_FOUND
        assert subagent_registry.get_for_thread(99, 42, "sa-1") is record
        assert record.task.cancelled() is False

    async def test_kill_is_fire_and_forget(self) -> None:
        """Kill returns before the cancelled task finishes its own cleanup."""
        task = track(asyncio.create_task(slow_cleanup_coro()))
        subagent_registry.register(make_record("sa-1", task=task))

        outcome = subagent_registry.kill(storage_id=99, thread_id=42, subagent_id="sa-1")

        assert outcome is KillOutcome.KILLED
        assert not task.done()
        for _ in range(100):
            if task.done():
                break
            await asyncio.sleep(0.01)
        assert task.cancelled() is True


class TestSingleton:
    """The registry is a singleton shared through the module-level instance."""

    def test_module_singleton_is_the_only_instance(self) -> None:
        """SubagentRegistry() returns the same object as subagent_registry."""
        assert SubagentRegistry() is subagent_registry
