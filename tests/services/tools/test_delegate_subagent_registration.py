"""DelegateTool registry wiring: inner-task capture and cleanup on every exit path."""

from __future__ import annotations

import asyncio
from typing import Any
from unittest.mock import Mock, patch

import pytest

import chibi.config  # noqa: F401
from chibi.schemas.app import ChatResponseSchema, ModelChangeSchema
from chibi.services.providers.tools.common import DelegateTool
from chibi.services.providers.tools.exceptions import ToolException
from chibi.services.subagent_registry import SubagentRecord, make_prompt_preview, subagent_registry

PROMPT = "do something"


async def fake_models_available(user_id: int, **kwargs: Any) -> list[ModelChangeSchema]:
    """Fake available-models list matching the delegation target."""
    return [ModelChangeSchema(provider="prov", name="gpt-x", display_name="GPT-X", image_generation=False)]


async def fake_subagent_ok(**kwargs: Any) -> ChatResponseSchema:
    """Fake subagent runner returning a normal answer."""
    return ChatResponseSchema(answer="delegated answer", provider="prov", model="gpt-x", usage=None)


async def fake_subagent_hanging(**kwargs: Any) -> ChatResponseSchema:
    """Fake subagent runner that never finishes on its own."""
    await asyncio.sleep(30)
    raise AssertionError("unreachable")  # pragma: no cover


def delegate_kwargs(**overrides: Any) -> dict[str, Any]:
    """Build a valid delegation kwargs payload targeting thread 42.

    Args:
        overrides: Values replacing the defaults.

    Returns:
        The kwargs payload for ``DelegateTool.function``.
    """
    kwargs: dict[str, Any] = {
        "user_id": 1,
        "caller_model": "caller-model",
        "caller_provider": "caller-provider",
        "caller_storage_id": 99,
        "caller_thread_id": 42,
    }
    kwargs.update(overrides)
    return kwargs


async def wait_for_registry_record() -> list[SubagentRecord]:
    """Yield control until the delegation has registered its record.

    Returns:
        The current-thread registry snapshot (possibly empty on timeout).
    """
    for _ in range(500):
        records = subagent_registry.list_for_thread(99, 42)
        if records:
            return records
        await asyncio.sleep(0)
    return subagent_registry.list_for_thread(99, 42)


@pytest.fixture(autouse=True)
def clean_registry() -> Any:
    """Reset the registry singleton around a test."""
    subagent_registry._records.clear()
    yield
    subagent_registry._records.clear()


class TestSuccessPathRegistration:
    """The record created while a delegation is running."""

    async def test_record_describes_the_running_delegation(self) -> None:
        """The registered record carries the delegation target and prompt preview."""
        captured: dict[str, Any] = {}

        async def fake_subagent(**kwargs: Any) -> ChatResponseSchema:
            captured["current_task"] = asyncio.current_task()
            captured["records"] = subagent_registry.list_for_thread(99, 42)
            return ChatResponseSchema(answer="delegated answer", provider="prov", model="gpt-x", usage=None)

        with (
            patch("chibi.services.providers.tools.common.get_sub_agent_response", fake_subagent),
            patch("chibi.services.providers.tools.common.get_models_available_to_user", fake_models_available),
        ):
            result = await DelegateTool.function(
                prompt="multi\nline prompt",
                provider_and_model="prov/gpt-x",
                subagent_name="worker",
                **delegate_kwargs(),
            )

        assert result == {"response": "delegated answer"}
        records = captured["records"]
        assert len(records) == 1
        record = records[0]
        assert record.storage_id == 99
        assert record.thread_id == 42
        assert record.provider_name == "prov"
        assert record.model_name == "gpt-x"
        assert record.subagent_name == "worker"
        assert record.prompt_preview == make_prompt_preview("multi\nline prompt")

    async def test_registered_task_is_the_inner_subagent_task(self) -> None:
        """The record's task is the dedicated inner task, not the ancestor task."""
        captured: dict[str, Any] = {}
        created: list[asyncio.Task[Any]] = []
        real_create_task = asyncio.create_task

        def capturing_create_task(coro: Any, **kwargs: Any) -> asyncio.Task[Any]:
            """Wrap create_task to capture the delegation's inner task.

            Args:
                coro: The coroutine scheduled by the code under test.
                **kwargs: Forwarded keyword arguments.

            Returns:
                The created task.
            """
            task = real_create_task(coro, **kwargs)
            created.append(task)
            return task

        async def fake_subagent(**kwargs: Any) -> ChatResponseSchema:
            captured["current_task"] = asyncio.current_task()
            return ChatResponseSchema(answer="delegated answer", provider="prov", model="gpt-x", usage=None)

        with (
            patch("chibi.services.providers.tools.common.get_sub_agent_response", fake_subagent),
            patch("chibi.services.providers.tools.common.get_models_available_to_user", fake_models_available),
            patch(
                "chibi.services.providers.tools.common.asyncio.create_task",
                side_effect=capturing_create_task,
            ),
        ):
            await DelegateTool.function(prompt=PROMPT, provider_and_model="prov/gpt-x", **delegate_kwargs())

        assert len(created) == 1
        inner = created[0]
        assert inner.get_name().startswith("subagent-")
        # The runner coro executes inside the inner task: the record's handle
        # is exactly that task, never the ancestor running DelegateTool.function.
        assert captured["current_task"] is inner
        assert subagent_registry.list_for_thread(99, 42) == []

    async def test_registry_is_empty_after_success(self) -> None:
        """The finally block unregisters the record once the delegation returns."""
        with (
            patch("chibi.services.providers.tools.common.get_sub_agent_response", fake_subagent_ok),
            patch("chibi.services.providers.tools.common.get_models_available_to_user", fake_models_available),
        ):
            await DelegateTool.function(prompt=PROMPT, provider_and_model="prov/gpt-x", **delegate_kwargs())

        assert subagent_registry.list_for_thread(99, 42) == []


class TestTimeoutPath:
    """The wait_for timeout branch cleans up the record and emits the finish event."""

    async def test_timeout_unregisters_record_and_emits_finished(self) -> None:
        """A timed-out delegation leaves no record and emits subagent_finished."""
        tracker = Mock()

        with (
            pytest.raises(ToolException, match="Timed out"),
            patch("chibi.services.providers.tools.common.get_sub_agent_response", fake_subagent_hanging),
            patch("chibi.services.providers.tools.common.get_models_available_to_user", fake_models_available),
            patch("chibi.services.providers.tools.common.subagent_tracker", tracker),
        ):
            await DelegateTool.function(
                prompt=PROMPT,
                provider_and_model="prov/gpt-x",
                timeout=0.01,
                **delegate_kwargs(),
            )

        assert subagent_registry.list_for_thread(99, 42) == []
        assert tracker.subagent_started.call_count == 1
        assert tracker.subagent_finished.call_count == 1


class TestCancellationPath:
    """Outer cancellation propagates instead of being swallowed."""

    async def test_cancellation_propagates_and_unregisters(self) -> None:
        """Cancelling the parent cancels the delegation, keeps CancelledError and cleans up."""
        tracker = Mock()

        with (
            patch("chibi.services.providers.tools.common.get_sub_agent_response", fake_subagent_hanging),
            patch("chibi.services.providers.tools.common.get_models_available_to_user", fake_models_available),
            patch("chibi.services.providers.tools.common.subagent_tracker", tracker),
        ):
            outer = asyncio.create_task(
                DelegateTool.function(prompt=PROMPT, provider_and_model="prov/gpt-x", **delegate_kwargs())
            )
            records = await wait_for_registry_record()
            assert len(records) == 1
            inner = records[0].task

            outer.cancel()
            # The cancellation must surface as CancelledError: converting it
            # into a ToolException would swallow it (AGENTS.md §5.4).
            with pytest.raises(asyncio.CancelledError):
                await outer

        assert subagent_registry.list_for_thread(99, 42) == []
        assert inner.done() and inner.cancelled()
        assert tracker.subagent_started.call_count == 1
        assert tracker.subagent_finished.call_count == 1


class TestRegisterFailurePath:
    """A failure raised by register itself still leaves a clean registry."""

    async def test_register_raising_still_unregisters_tolerantly(self) -> None:
        """A register failure propagates, the finally unregisters and no record leaks."""
        tracker = Mock()
        created: list[asyncio.Task[Any]] = []
        real_create_task = asyncio.create_task

        def capturing_create_task(coro: Any, **kwargs: Any) -> asyncio.Task[Any]:
            """Wrap create_task to keep a handle on the inner delegation task.

            Args:
                coro: The coroutine scheduled by the code under test.
                **kwargs: Forwarded keyword arguments.

            Returns:
                The created task.
            """
            task = real_create_task(coro, **kwargs)
            created.append(task)
            return task

        with (
            pytest.raises(RuntimeError, match="registry exploded"),
            patch("chibi.services.providers.tools.common.get_sub_agent_response", fake_subagent_ok),
            patch("chibi.services.providers.tools.common.get_models_available_to_user", fake_models_available),
            patch("chibi.services.providers.tools.common.subagent_tracker", tracker),
            patch(
                "chibi.services.providers.tools.common.asyncio.create_task",
                side_effect=capturing_create_task,
            ),
            patch.object(subagent_registry, "register", side_effect=RuntimeError("registry exploded")),
        ):
            await DelegateTool.function(prompt=PROMPT, provider_and_model="prov/gpt-x", **delegate_kwargs())

        assert subagent_registry.list_for_thread(99, 42) == []
        assert tracker.subagent_finished.call_count == 1
        # The inner task escaped registration, so nothing else cancels it.
        for task in created:
            task.cancel()
        await asyncio.gather(*created, return_exceptions=True)
