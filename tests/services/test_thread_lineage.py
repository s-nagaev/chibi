"""Tests for thread fork lineage storage (ThreadForkInfo and its helpers)."""

import json
import pickle
from pathlib import Path

from chibi.models import ThreadForkInfo, User
from chibi.services.user import (
    delete_thread_lineage,
    get_thread_lineage,
    set_thread_lineage,
)
from chibi.storage.local import LocalStorage


def test_user_defaults_thread_forks_to_empty_dict() -> None:
    """Test that a freshly created User carries an empty thread_forks mapping."""
    user = User(id=1)
    assert user.thread_forks == {}


def test_user_deserializes_legacy_dict_without_thread_forks() -> None:
    """Test that a serialized User produced before thread_forks existed still loads."""
    legacy = User(id=2).model_dump()
    del legacy["thread_forks"]

    user = User(**legacy)

    assert user.id == 2
    assert user.thread_forks == {}


def test_user_deserializes_legacy_json_without_thread_forks() -> None:
    """Test that a legacy Redis JSON payload without thread_forks validates."""
    legacy = User(id=3).model_dump()
    del legacy["thread_forks"]
    payload = json.dumps(legacy)

    user = User.model_validate_json(payload)

    assert user.id == 3
    assert user.thread_forks == {}


async def test_user_deserializes_legacy_pickle_without_thread_forks(tmp_path: Path) -> None:
    """Test that LocalStorage loads a pre-fork-era pickle file lacking thread_forks."""
    legacy = User(id=4).model_dump()
    del legacy["thread_forks"]
    filename = tmp_path / "4.pkl"
    with open(filename, "wb") as f:
        pickle.dump(legacy, f)

    db = LocalStorage(storage_path=str(tmp_path))
    user = await db.get_or_create_user(user_id=4)

    assert user.id == 4
    assert user.thread_forks == {}


async def test_set_and_get_thread_lineage_roundtrip(tmp_path: Path) -> None:
    """Test that a lineage record is persisted and read back from storage."""
    db = LocalStorage(storage_path=str(tmp_path))

    await set_thread_lineage.__wrapped__(db, storage_id=1, thread_id=100, parent_thread_id=42, boundary_message_id=7)

    user = await db.get_or_create_user(user_id=1)
    assert user.thread_forks[100].parent_thread_id == 42
    assert user.thread_forks[100].boundary_message_id == 7
    assert user.thread_forks[100].forked_at > 0

    fresh_db = LocalStorage(storage_path=str(tmp_path))
    record = await get_thread_lineage.__wrapped__(fresh_db, storage_id=1, thread_id=100)
    assert record is not None
    assert record == ThreadForkInfo(parent_thread_id=42, boundary_message_id=7, forked_at=record.forked_at)
    assert record.parent_thread_id == 42
    assert record.boundary_message_id == 7


async def test_get_thread_lineage_returns_none_for_unknown_thread(tmp_path: Path) -> None:
    """Test that a thread without a lineage record yields None."""
    db = LocalStorage(storage_path=str(tmp_path))

    record = await get_thread_lineage.__wrapped__(db, storage_id=1, thread_id=999)

    assert record is None


async def test_set_thread_lineage_overwrites_existing_record(tmp_path: Path) -> None:
    """Test that setting lineage twice replaces the previous record."""
    db = LocalStorage(storage_path=str(tmp_path))
    await set_thread_lineage.__wrapped__(db, storage_id=1, thread_id=5, parent_thread_id=10, boundary_message_id=100)
    await set_thread_lineage.__wrapped__(db, storage_id=1, thread_id=5, parent_thread_id=20, boundary_message_id=200)

    record = await get_thread_lineage.__wrapped__(db, storage_id=1, thread_id=5)

    assert record is not None
    assert record.parent_thread_id == 20
    assert record.boundary_message_id == 200


async def test_delete_thread_lineage_removes_record(tmp_path: Path) -> None:
    """Test that deletion removes the record and tolerates absent entries."""
    db = LocalStorage(storage_path=str(tmp_path))
    await set_thread_lineage.__wrapped__(db, storage_id=1, thread_id=5, parent_thread_id=10, boundary_message_id=100)

    await delete_thread_lineage.__wrapped__(db, storage_id=1, thread_id=5)
    assert await get_thread_lineage.__wrapped__(db, storage_id=1, thread_id=5) is None

    await delete_thread_lineage.__wrapped__(db, storage_id=1, thread_id=5)
    await delete_thread_lineage.__wrapped__(db, storage_id=1, thread_id=777)
