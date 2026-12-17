"""Tests for the /drop_thread fork-awareness policy.

A thread with forks may still be dropped, but the command must warn: the
forks' ancestor memory search may still surface the deleted thread's archived
messages for up to 180 days, until automatic pruning removes them. The fork
warning is sent before the forum topic is deleted, so it actually reaches the
user, and the dropped thread's own lineage record is cleaned up as well.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast
from unittest.mock import AsyncMock, patch

import pytest

from chibi.services.bot import handle_drop_thread
from chibi.services.user import get_thread_children, set_thread_lineage
from chibi.storage.local import LocalStorage

if TYPE_CHECKING:
    from chibi.interfaces.interface import UserInterface


class _FakeDropInterface:
    """Minimal interface surface handle_drop_thread touches."""

    user_data = "user-1"
    chat_data = "chat-1"
    user_id = 1
    storage_id = 321
    thread_id = 42

    def __init__(self, delete_result: bool = True) -> None:
        self._delete_result = delete_result
        self.sent_messages: list[str] = []

    async def send_message(self, message: str, **kwargs: Any) -> None:
        self.sent_messages.append(message)

    async def delete_thread(self) -> bool:
        return self._delete_result


@pytest.mark.asyncio
async def test_get_thread_children_returns_only_direct_forks_sorted(tmp_path: Any) -> None:
    """Only threads whose lineage points at the parent are returned, sorted."""
    db = LocalStorage(storage_path=str(tmp_path))
    await set_thread_lineage.__wrapped__(db, storage_id=701, thread_id=30, parent_thread_id=7, boundary_message_id=1)
    await set_thread_lineage.__wrapped__(db, storage_id=701, thread_id=20, parent_thread_id=7, boundary_message_id=2)
    await set_thread_lineage.__wrapped__(db, storage_id=701, thread_id=40, parent_thread_id=9, boundary_message_id=3)

    children = await get_thread_children.__wrapped__(db, storage_id=701, thread_id=7)

    assert children == [20, 30]


@pytest.mark.asyncio
async def test_get_thread_children_empty_for_childless_thread(tmp_path: Any) -> None:
    """A thread nobody forked from has no children."""
    db = LocalStorage(storage_path=str(tmp_path))
    await set_thread_lineage.__wrapped__(db, storage_id=702, thread_id=30, parent_thread_id=7, boundary_message_id=1)

    children = await get_thread_children.__wrapped__(db, storage_id=702, thread_id=8)

    assert children == []


@pytest.mark.asyncio
async def test_drop_prompt_warns_about_forks() -> None:
    """The pre-confirm prompt warns when the thread has forks."""
    fake = _FakeDropInterface()

    with (
        patch("chibi.services.bot.get_thread_children", new=AsyncMock(return_value=[55, 66])),
    ):
        await handle_drop_thread(interface=cast("UserInterface", fake), args=[])

    assert len(fake.sent_messages) == 1
    assert "fork" in fake.sent_messages[0]
    assert "180 days" in fake.sent_messages[0]
    assert "/drop_thread confirm" in fake.sent_messages[0]


@pytest.mark.asyncio
async def test_drop_prompt_without_forks_keeps_the_plain_warning() -> None:
    """The pre-confirm prompt stays unchanged for a childless thread."""
    fake = _FakeDropInterface()

    with (
        patch("chibi.services.bot.get_thread_children", new=AsyncMock(return_value=[])),
    ):
        await handle_drop_thread(interface=cast("UserInterface", fake), args=[])

    assert len(fake.sent_messages) == 1
    assert "fork" not in fake.sent_messages[0]
    assert "/drop_thread confirm" in fake.sent_messages[0]


@pytest.mark.asyncio
async def test_drop_of_thread_with_forks_proceeds_and_reports_the_consequence() -> None:
    """A confirmed drop of a forked thread succeeds and reports the search impact."""
    fake = _FakeDropInterface()

    with (
        patch("chibi.services.bot.get_thread_children", new=AsyncMock(return_value=[55])),
        patch("chibi.services.bot.reset_chat_history", new=AsyncMock()) as reset_mock,
        patch("chibi.services.bot.delete_thread_from_map", new=AsyncMock()) as map_mock,
        patch("chibi.services.bot.delete_thread_lineage", new=AsyncMock()) as lineage_mock,
        patch("chibi.services.bot.UsageCacheStore") as store_cls,
    ):
        await handle_drop_thread(interface=cast("UserInterface", fake), args=["confirm"])

    reset_mock.assert_awaited_once_with(storage_id=321, thread_id=42)
    map_mock.assert_awaited_once_with(storage_id=321, thread_id=42)
    lineage_mock.assert_awaited_once_with(storage_id=321, thread_id=42)
    store_cls.return_value.invalidate.assert_called_once_with(user_id=321, thread_id=42)
    assert len(fake.sent_messages) == 1
    assert "fork" in fake.sent_messages[0]
    assert "180 days" in fake.sent_messages[0]


@pytest.mark.asyncio
async def test_drop_of_childless_thread_sends_no_fork_warning() -> None:
    """A confirmed drop of a childless thread sends no fork warning."""
    fake = _FakeDropInterface()

    with (
        patch("chibi.services.bot.get_thread_children", new=AsyncMock(return_value=[])),
        patch("chibi.services.bot.reset_chat_history", new=AsyncMock()),
        patch("chibi.services.bot.delete_thread_from_map", new=AsyncMock()),
        patch("chibi.services.bot.delete_thread_lineage", new=AsyncMock()),
        patch("chibi.services.bot.UsageCacheStore"),
    ):
        await handle_drop_thread(interface=cast("UserInterface", fake), args=["confirm"])

    assert fake.sent_messages == []


@pytest.mark.asyncio
async def test_drop_failure_reports_error_after_fork_warning() -> None:
    """A failed deletion still sends the pre-delete fork warning, then the error."""
    fake = _FakeDropInterface(delete_result=False)

    with (
        patch("chibi.services.bot.get_thread_children", new=AsyncMock(return_value=[55])),
    ):
        await handle_drop_thread(interface=cast("UserInterface", fake), args=["confirm"])

    assert len(fake.sent_messages) == 2
    assert "fork" in fake.sent_messages[0]
    assert "180 days" in fake.sent_messages[0]
    assert "Failed to delete" in fake.sent_messages[1]


@pytest.mark.asyncio
async def test_drop_of_default_thread_is_refused() -> None:
    """Thread 0 cannot be dropped regardless of forks."""
    fake = _FakeDropInterface()
    fake.thread_id = 0

    await handle_drop_thread(interface=cast("UserInterface", fake), args=["confirm"])

    assert fake.sent_messages == ["❌ Cannot delete the default thread."]


@pytest.mark.asyncio
async def test_default_thread_lookup_does_not_touch_children() -> None:
    """The default-thread guard short-circuits before the children lookup."""
    fake = _FakeDropInterface()
    fake.thread_id = 0

    with (
        patch(
            "chibi.services.bot.get_thread_children",
            new=AsyncMock(side_effect=AssertionError("must not run")),
        ),
    ):
        await handle_drop_thread(interface=cast("UserInterface", fake), args=[])

    assert fake.sent_messages == ["❌ Cannot delete the default thread."]
