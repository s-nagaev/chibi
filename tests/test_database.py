import json as json_module
import pickle
from typing import cast

import pytest
from fakeredis import FakeAsyncRedis
from freezegun import freeze_time

from chibi.config import gpt_settings
from chibi.models import Message, SelectedModel, ThreadUsageRecord, User
from chibi.services.user import purge_thread
from chibi.storage.database import Database
from chibi.storage.local import LocalStorage
from chibi.storage.redis import RedisStorage


# Fixture to provide different storage instances
@pytest.fixture(params=["local", "redis"])
async def storage(request, tmp_path, monkeypatch):
    """Provides instances of different Database implementations."""
    if request.param == "local":
        # LocalStorage setup
        local_storage = LocalStorage(storage_path=str(tmp_path))
        yield local_storage

    if request.param == "redis":
        fake = FakeAsyncRedis()

        async def fake_create(cls, url: str, password=None, db=0) -> RedisStorage:
            inst = cls(url, password, db)
            inst.redis = fake
            return inst

        monkeypatch.setattr(RedisStorage, "create", classmethod(fake_create), raising=True)
        redis_storage = await RedisStorage.create("redis://localhost", None, 0)
        await redis_storage.redis.flushdb()
        yield redis_storage
        await redis_storage.close()


async def test_create_user(storage: Database) -> None:
    """Tests getting or creating a user."""
    user_id = 123

    user = await storage.get_or_create_user(user_id)
    assert user is not None

    assert isinstance(user, User)
    assert user.id == user_id


async def test_save_and_get_existent_user(storage: Database) -> None:
    user_id = 123
    active_model = "test_model"
    active_provider = "test_provider"
    user = await storage.get_or_create_user(user_id)
    user.thread_selected_llm[0] = SelectedModel(name=active_model, provider_name=active_provider)
    await storage.save_user(user)

    refreshed_user = await storage.get_or_create_user(user_id)
    assert refreshed_user is not None
    assert isinstance(refreshed_user, User)
    assert refreshed_user.get_active_llm_model(thread_id=0) == active_model
    assert refreshed_user.thread_selected_llm[0].provider_name == active_provider


async def test_save_and_get_thread_working_dir(storage: Database) -> None:
    """Tests that a thread-scoped working directory survives the save/get round trip."""
    user_id = 123
    thread_dir = "/tmp/project"

    user = await storage.get_or_create_user(user_id)
    user.thread_working_dirs[5] = thread_dir
    await storage.save_user(user)

    refreshed_user = await storage.get_or_create_user(user_id)
    assert refreshed_user is not None
    assert refreshed_user.get_effective_working_dir(thread_id=5) == thread_dir
    assert refreshed_user.get_effective_working_dir(thread_id=99) == refreshed_user.working_dir


async def test_add_and_get_messages(storage: Database) -> None:
    user_id = 123
    user = await storage.get_or_create_user(user_id)

    message1 = Message(role="user", content="Hello")
    message2 = Message(role="assistant", content="Hi there!")

    await storage.add_message(user=user, message=message1, thread_id=0)
    await storage.add_message(user=user, message=message2, thread_id=0)

    messages = await storage.get_messages(user=user, thread_id=0)
    assert messages
    assert len(messages) == 2
    assert messages[0]["role"] == message1.role
    assert messages[0]["content"] == message1.content
    assert messages[1]["role"] == message2.role
    assert messages[1]["content"] == message2.content


async def test_drop_messages(storage: Database) -> None:
    user_id = 123
    user = await storage.get_or_create_user(user_id)

    message1 = Message(role="user", content="Hello")
    message2 = Message(role="assistant", content="Hi there!")

    await storage.add_message(user=user, message=message1, thread_id=0)
    await storage.add_message(user=user, message=message2, thread_id=0)

    await storage.drop_messages(user=user, thread_id=0)

    messages = await storage.get_messages(user=user, thread_id=0)
    assert not messages


@freeze_time("2025-01-01 00:00:00")
async def test_messages_with_ttl(storage: Database, monkeypatch: pytest.MonkeyPatch) -> None:
    """Messages written under a finite TTL expire and stop being readable."""
    monkeypatch.setattr(gpt_settings, "max_conversation_age_minutes", 360)

    user_id = 123
    user = await storage.get_or_create_user(user_id)

    message1 = Message(role="user", content="Hello")
    message2 = Message(role="assistant", content="Hi there!")

    await storage.add_message(user=user, message=message1, ttl=10, thread_id=0)
    await storage.add_message(user=user, message=message2, ttl=15, thread_id=0)

    with freeze_time("2025-01-01 00:00:11"):
        messages = await storage.get_messages(user=user, thread_id=0)
        assert messages
        assert len(messages) == 1
        assert messages[0]["role"] == message2.role
        assert messages[0]["content"] == message2.content


async def test_thread_isolation(storage: Database) -> None:
    """Verify messages with different thread_id don't mix."""
    user_id = 123
    user = await storage.get_or_create_user(user_id)

    # Add messages to thread 0 (global)
    message_global = Message(role="user", content="Global message")
    await storage.add_message(user=user, message=message_global, thread_id=0)

    # Add messages to thread 1
    message_thread1 = Message(role="user", content="Thread 1 message")
    await storage.add_message(user=user, message=message_thread1, thread_id=1)

    # Add messages to thread 2
    message_thread2 = Message(role="user", content="Thread 2 message")
    await storage.add_message(user=user, message=message_thread2, thread_id=2)

    # Get messages for each thread
    global_messages = await storage.get_messages(user=user, thread_id=0)
    thread1_messages = await storage.get_messages(user=user, thread_id=1)
    thread2_messages = await storage.get_messages(user=user, thread_id=2)

    # Verify thread isolation
    assert len(global_messages) == 1
    assert global_messages[0]["content"] == "Global message"

    assert len(thread1_messages) == 1
    assert thread1_messages[0]["content"] == "Thread 1 message"

    assert len(thread2_messages) == 1
    assert thread2_messages[0]["content"] == "Thread 2 message"


async def test_drop_messages_specific_thread(storage: Database) -> None:
    """Verify drop only affects specified thread."""
    user_id = 123
    user = await storage.get_or_create_user(user_id)

    # Add messages to thread 0 (global)
    msg_global1 = Message(role="user", content="Global 1")
    msg_global2 = Message(role="assistant", content="Global 2")
    await storage.add_message(user=user, message=msg_global1, thread_id=0)
    await storage.add_message(user=user, message=msg_global2, thread_id=0)

    # Add messages to thread 1
    msg_thread1 = Message(role="user", content="Thread 1 message")
    await storage.add_message(user=user, message=msg_thread1, thread_id=1)

    # Drop only thread 1 messages
    await storage.drop_messages(user=user, thread_id=1)

    # Verify thread 0 messages still exist
    global_messages = await storage.get_messages(user=user, thread_id=0)
    assert len(global_messages) == 2

    # Verify thread 1 messages are gone
    thread1_messages = await storage.get_messages(user=user, thread_id=1)
    assert len(thread1_messages) == 0


async def test_message_visibility_round_trip(storage: Database) -> None:
    """A Message's visibility field survives the write/read cycle in every backend."""
    user_id = 42
    user = await storage.get_or_create_user(user_id)

    visible = Message(role="assistant", content="Delivered text", visibility="visible")
    hidden = Message(role="assistant", content="private CoT", visibility="hidden")

    await storage.add_message(user=user, message=visible, thread_id=0)
    await storage.add_message(user=user, message=hidden, thread_id=0)

    raw = await storage.get_messages(user=user, thread_id=0)
    raw.sort(key=lambda msg: msg["content"])
    assert [msg["visibility"] for msg in raw] == ["visible", "hidden"]

    conversation = await storage.get_conversation_messages(user=user, thread_id=0)
    conversation.sort(key=lambda msg: msg.content)
    assert [msg.visibility for msg in conversation] == ["visible", "hidden"]


async def test_legacy_message_without_visibility_reads_back_visible(storage: Database) -> None:
    """A stored message predating the visibility field reads back as visible.

    No destructive backfill: the raw stored record must remain fieldless after
    the read. The record is injected below through each backend's raw layer,
    exactly as a message written before the field existed would look.
    """
    import json as _json

    user_id = 43
    legacy_id = 99001
    user = await storage.get_or_create_user(user_id)

    if isinstance(storage, RedisStorage):
        message_key = f"user:{user_id}:message:{legacy_id}"
        await storage.redis.set(name=message_key, value=_json.dumps({"role": "assistant", "content": "legacy"}))
    else:
        # LocalStorage: rewrite the persisted user pickle with a fieldless
        # message dict, mimicking a record written before the field existed.
        from pickle import dump, load

        local = cast(LocalStorage, storage)
        filename = local._get_storage_filename(user_id)
        with open(filename, "rb") as f:
            data = load(f)
        data["messages"].append({"role": "assistant", "content": "legacy", "id": legacy_id, "expire_at": None})
        with open(filename, "wb") as f:
            dump(data, f)

    conversation = await storage.get_conversation_messages(user=user, thread_id=0)
    legacy = [msg for msg in conversation if msg.content == "legacy"]
    assert len(legacy) == 1
    assert legacy[0].visibility == "visible"

    # No destructive backfill: the raw record still has no visibility field.
    if isinstance(storage, RedisStorage):
        raw_record = await storage.redis.get(f"user:{user_id}:message:{legacy_id}")
        assert raw_record is not None
        assert "visibility" not in _json.loads(raw_record)
    else:
        from pickle import load

        with open(local._get_storage_filename(user_id), "rb") as f:
            data = load(f)
        stored = [msg for msg in data["messages"] if msg.get("content") == "legacy"]
        assert len(stored) == 1
        assert "visibility" not in stored[0]


@freeze_time("2025-01-01 00:00:00")
async def test_messages_with_ttl_zero_never_expire(storage: Database) -> None:
    """A message written with ttl=0 carries no expiration on either backend."""
    user_id = 150
    user = await storage.get_or_create_user(user_id)
    message = Message(role="user", content="Forever")

    await storage.add_message(user=user, message=message, ttl=0, thread_id=0)

    if isinstance(storage, RedisStorage):
        assert await storage.redis.pttl(f"user:{user_id}:message:{message.id}") == -1
    else:
        local = cast(LocalStorage, storage)
        with open(local._get_storage_filename(user_id), "rb") as f:
            data = pickle.load(f)
        assert data["messages"][0]["expire_at"] is None

    with freeze_time("2026-01-01 00:00:00"):
        messages = await storage.get_messages(user=user, thread_id=0)
        assert [msg["content"] for msg in messages] == ["Forever"]


@freeze_time("2025-01-01 00:00:00")
async def test_local_read_bypasses_past_expire_at_under_ttl_zero(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    """Under ttl=0 the local read ignores legacy expirations; under a finite TTL it does not."""
    storage = LocalStorage(storage_path=str(tmp_path))
    user = await storage.get_or_create_user(151)
    await storage.add_message(user=user, message=Message(role="user", content="Resurrected"), ttl=60, thread_id=0)

    monkeypatch.setattr(gpt_settings, "max_conversation_age_minutes", 360)
    with freeze_time("2025-01-01 01:00:00"):
        assert await storage.get_messages(user=user, thread_id=0) == []

    monkeypatch.setattr(gpt_settings, "max_conversation_age_minutes", 0)
    with freeze_time("2025-01-01 01:00:00"):
        messages = await storage.get_messages(user=user, thread_id=0)
        assert [msg["content"] for msg in messages] == ["Resurrected"]


async def test_persist_sweep_clears_only_message_key_expirations(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The startup sweep persists message keys and leaves non-message keys and expired-free keys alone."""
    monkeypatch.setattr(gpt_settings, "max_conversation_age_minutes", 0)
    storage = RedisStorage(url="redis://localhost")
    storage.redis = FakeAsyncRedis()

    await storage.redis.set("user:1:message:1", json_module.dumps({"role": "user", "content": "a"}))
    await storage.redis.expire("user:1:message:1", 60)
    await storage.redis.set("user:1:thread:2:message:3", json_module.dumps({"role": "user", "content": "b"}))
    await storage.redis.expire("user:1:thread:2:message:3", 60)
    await storage.redis.set("user:1:usage", "not-a-message")
    await storage.redis.expire("user:1:usage", 60)

    await storage._persist_message_keys()

    assert await storage.redis.pttl("user:1:message:1") == -1
    assert await storage.redis.pttl("user:1:thread:2:message:3") == -1
    assert await storage.redis.pttl("user:1:usage") > 0

    await storage._persist_message_keys()
    assert await storage.redis.pttl("user:1:message:1") == -1


async def test_persist_sweep_skipped_under_finite_ttl(monkeypatch: pytest.MonkeyPatch) -> None:
    """With a finite configured TTL the sweep is a no-op: message keys keep their expirations."""
    monkeypatch.setattr(gpt_settings, "max_conversation_age_minutes", 360)
    storage = RedisStorage(url="redis://localhost")
    storage.redis = FakeAsyncRedis()

    await storage.redis.set("user:1:message:1", json_module.dumps({"role": "user", "content": "a"}))
    await storage.redis.expire("user:1:message:1", 60)

    await storage._persist_message_keys()

    assert await storage.redis.pttl("user:1:message:1") > 0


async def test_purge_thread_removes_messages_and_all_settings(storage: Database) -> None:
    """purge_thread deletes the thread messages and every per-thread settings mapping."""
    user_id = 152
    thread_id = 7
    user = await storage.get_or_create_user(user_id)
    await storage.add_message(user=user, message=Message(role="user", content="Bye"), thread_id=thread_id)
    user.thread_names[thread_id] = "Name"
    user.thread_notes[thread_id] = "Note"
    user.thread_working_dirs[thread_id] = "/tmp/project"
    user.thread_selected_llm[thread_id] = SelectedModel(name="m", provider_name="p")
    user.thread_selected_image_model[thread_id] = SelectedModel(name="m", provider_name="p")
    user.thread_selected_video_model[thread_id] = SelectedModel(name="m", provider_name="p")
    user.thread_usage[thread_id] = ThreadUsageRecord(prompt_tokens=1, model="m", message_count=1)
    await storage.save_user(user)

    await purge_thread.__wrapped__(storage, storage_id=user_id, thread_id=thread_id)

    user_after = await storage.get_or_create_user(user_id)
    assert await storage.get_messages(user=user_after, thread_id=thread_id) == []
    if isinstance(storage, LocalStorage):
        assert thread_id not in user_after.thread_messages_map
    thread_mappings = (
        user_after.thread_names,
        user_after.thread_notes,
        user_after.thread_working_dirs,
        user_after.thread_selected_llm,
        user_after.thread_selected_image_model,
        user_after.thread_selected_video_model,
        user_after.thread_usage,
    )
    for mapping in thread_mappings:
        assert thread_id not in mapping


async def test_purge_thread_is_safe_for_unknown_thread(storage: Database) -> None:
    """purge_thread on a thread id that never existed completes without raising."""
    await purge_thread.__wrapped__(storage, storage_id=153, thread_id=42)


def test_config_default_messages_ttl_is_zero() -> None:
    """The shipped default keeps messages forever (0 minutes = no expiration)."""
    assert type(gpt_settings).model_fields["max_conversation_age_minutes"].default == 0


@freeze_time("2025-01-01 00:00:00")
async def test_local_drop_messages_removes_empty_thread_entry(tmp_path) -> None:
    """Dropping a thread's messages removes its (empty) entry from the local thread map."""
    storage = LocalStorage(storage_path=str(tmp_path))
    user = await storage.get_or_create_user(154)
    await storage.add_message(user=user, message=Message(role="user", content="Bye"), ttl=60, thread_id=9)

    await storage.drop_messages(user=user, thread_id=9)

    refreshed = await storage.get_or_create_user(154)
    assert 9 not in refreshed.thread_messages_map
    assert await storage.get_messages(user=refreshed, thread_id=9) == []
