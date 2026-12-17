"""Tests for forking without recopying the parent's long-term memory.

``clone_thread_messages`` turns a clone into a fork in the memory sense: it
captures the parent's fork boundary before the first write, records the lineage
on the destination thread, and marks every clone with ``THREAD_FORK_CLONE_SOURCE``
so the archival wrapper leaves the destination ChromaDB collection empty.

The first group of tests drives the real local backend; the second group drives
the whole write path against a real embedded ChromaDB client whose embedding
function is a deterministic content hash, so no model is downloaded and no part
of the archival path is mocked.
"""

import asyncio
import hashlib
from collections.abc import Coroutine, Iterator
from pathlib import Path
from typing import Any, cast

import pytest
from chromadb import EmbeddingFunction
from chromadb.api.types import Documents, Embeddings

from chibi.config import application_settings
from chibi.memory.chroma import InternalChromaLongConversationMemory, with_chroma_archival
from chibi.models import COMPACTION_SEED_SOURCE, THREAD_FORK_CLONE_SOURCE, Message, User
from chibi.services.user import clone_thread_messages, get_thread_lineage
from chibi.storage.abstract import Database
from chibi.storage.local import LocalStorage
from chibi.utils.app import SingletonMeta

BATCH_TOKEN_LIMIT = 1_000_000
EMBEDDING_DIMENSION = 16

PARENT_QUESTION = "parent question about bicycles"
PARENT_ANSWER = "parent answer about bicycles"
CHILD_QUESTION = "child question asked after the fork"


class PinnedSourceStorage(LocalStorage):
    """Local backend whose one thread's history is served from a pinned list.

    ``LocalStorage`` strips message ids on read and mints fresh ones, so only a
    read whose ids the test controls can state the expected fork boundary
    exactly. Every other thread delegates to the real backend.
    """

    def __init__(self, storage_path: str, pinned_thread_id: int, pinned_messages: list[Message]) -> None:
        """Store the pinned thread together with the messages it must return.

        Args:
            storage_path: Directory the local backend keeps its files in.
            pinned_thread_id: Thread whose history the pinned list replaces.
            pinned_messages: Messages that thread's read returns.
        """
        super().__init__(storage_path=storage_path)
        self._pinned_thread_id = pinned_thread_id
        self._pinned_messages = pinned_messages

    async def get_conversation_messages(self, user: User, thread_id: int = 0) -> list[Message]:
        """Return the pinned history for the pinned thread, the real one otherwise.

        Args:
            user: The user whose conversation is read.
            thread_id: The message thread identifier.

        Returns:
            The thread's conversation messages.
        """
        if thread_id == self._pinned_thread_id:
            return list(self._pinned_messages)
        return await super().get_conversation_messages(user=user, thread_id=thread_id)


def test_fork_sentinel_is_distinct_from_the_compaction_seed() -> None:
    """The fork marker must not collide with the compaction seed marker.

    A cloned thread shares the ``Message.source`` channel with compaction seeds.
    Reusing ``COMPACTION_SEED_SOURCE`` would make a clone read as a seed-only
    history and silence the forced-compaction check on the fork.
    """
    assert THREAD_FORK_CLONE_SOURCE != COMPACTION_SEED_SOURCE


async def test_fork_records_the_pre_clone_boundary_and_marks_the_clones(tmp_path: Path) -> None:
    """The boundary is the largest source message id read before any write."""
    source = [
        Message(id=1_700_000_000_000_000_001, role="user", content=PARENT_QUESTION),
        Message(id=1_700_000_000_000_000_042, role="assistant", content=PARENT_ANSWER),
    ]
    db = PinnedSourceStorage(storage_path=str(tmp_path), pinned_thread_id=10, pinned_messages=source)
    user = await db.get_or_create_user(user_id=501)

    cloned_count = await clone_thread_messages.__wrapped__(
        db, storage_id=501, old_thread_id=10, new_thread_id=20, name="fork"
    )

    assert cloned_count == len(source)
    lineage = await get_thread_lineage.__wrapped__(db, storage_id=501, thread_id=20)
    assert lineage is not None
    assert lineage.parent_thread_id == 10
    assert lineage.boundary_message_id == max(message.id for message in source)

    stored = await db.get_conversation_messages(user=user, thread_id=20)
    assert [message.content for message in stored] == [message.content for message in source]
    assert all(message.source == THREAD_FORK_CLONE_SOURCE for message in stored)


async def test_fork_marks_every_clone_on_the_real_read_path(tmp_path: Path) -> None:
    """Every cloned row is sentinel-marked and the parent rows are left alone."""
    db = LocalStorage(storage_path=str(tmp_path))
    user = await db.get_or_create_user(user_id=502)
    for message in (
        Message(role="user", content=PARENT_QUESTION),
        Message(role="assistant", content=PARENT_ANSWER),
    ):
        await db.add_message(user=user, message=message, thread_id=7)

    await clone_thread_messages.__wrapped__(db, storage_id=502, old_thread_id=7, new_thread_id=8)

    parent = await db.get_conversation_messages(user=user, thread_id=7)
    cloned = await db.get_conversation_messages(user=user, thread_id=8)

    assert [message.content for message in cloned] == [PARENT_QUESTION, PARENT_ANSWER]
    assert all(message.source == THREAD_FORK_CLONE_SOURCE for message in cloned)
    assert all(message.source != THREAD_FORK_CLONE_SOURCE for message in parent)
    assert [message.content for message in parent] == [PARENT_QUESTION, PARENT_ANSWER]

    lineage = await get_thread_lineage.__wrapped__(db, storage_id=502, thread_id=8)
    assert lineage is not None
    assert lineage.parent_thread_id == 7
    assert lineage.boundary_message_id > 0


async def test_fork_from_thread_zero_records_the_unthreaded_parent(tmp_path: Path) -> None:
    """Thread 0 forks carry parent id 0 and still get marked clones."""
    db = LocalStorage(storage_path=str(tmp_path))
    user = await db.get_or_create_user(user_id=504)
    await db.add_message(user=user, message=Message(role="user", content=PARENT_QUESTION))

    cloned_count = await clone_thread_messages.__wrapped__(db, storage_id=504, old_thread_id=0, new_thread_id=13)

    assert cloned_count == 1
    cloned = await db.get_conversation_messages(user=user, thread_id=13)
    assert [message.content for message in cloned] == [PARENT_QUESTION]
    assert all(message.source == THREAD_FORK_CLONE_SOURCE for message in cloned)

    lineage = await get_thread_lineage.__wrapped__(db, storage_id=504, thread_id=13)
    assert lineage is not None
    assert lineage.parent_thread_id == 0
    assert lineage.boundary_message_id > 0


async def test_fork_of_an_empty_thread_records_a_zero_boundary(tmp_path: Path) -> None:
    """An empty parent yields no clones but a complete lineage record."""
    db = LocalStorage(storage_path=str(tmp_path))
    await db.get_or_create_user(user_id=503)

    cloned_count = await clone_thread_messages.__wrapped__(db, storage_id=503, old_thread_id=11, new_thread_id=12)

    assert cloned_count == 0
    lineage = await get_thread_lineage.__wrapped__(db, storage_id=503, thread_id=12)
    assert lineage is not None
    assert lineage.parent_thread_id == 11
    assert lineage.boundary_message_id == 0


class HashEmbeddingFunction(EmbeddingFunction):
    """Deterministic content-hash embeddings: no model download, stable ordering."""

    def __init__(self, dimension: int = EMBEDDING_DIMENSION) -> None:
        """Store the embedding dimension.

        Args:
            dimension: Number of digest bytes used as the vector.
        """
        self._dimension = dimension

    @staticmethod
    def name() -> str:
        """Return the name chromadb persists for this embedding function.

        Returns:
            The embedding-function name.
        """
        return "test-fork-content-hash"

    def get_config(self) -> dict[str, Any]:
        """Return the serializable configuration of this embedding function.

        Returns:
            The dimension the vectors are truncated to.
        """
        return {"dimension": self._dimension}

    @staticmethod
    def build_from_config(config: dict[str, Any]) -> "HashEmbeddingFunction":
        """Rebuild the embedding function from its persisted configuration.

        Args:
            config: Configuration produced by :meth:`get_config`.

        Returns:
            An equivalent embedding function.
        """
        return HashEmbeddingFunction(dimension=int(config["dimension"]))

    def __call__(self, input: Documents) -> Embeddings:
        """Embed documents as normalized digest bytes.

        Args:
            input: Documents to embed.

        Returns:
            One vector per document, as plain Python lists at runtime.
        """
        vectors = [
            [byte / 255.0 for byte in hashlib.sha256(document.encode()).digest()[: self._dimension]]
            for document in input
        ]
        return cast(Embeddings, vectors)


class RecordingTaskManager:
    """Stand-in for the fire-and-forget task manager that keeps its tasks awaitable."""

    def __init__(self) -> None:
        """Initialize an empty task list."""
        self.tasks: list[asyncio.Task[None]] = []

    def run_task(
        self,
        coro: Coroutine[Any, Any, None],
        user_id: int,
        thread_id: int = 0,
        timeout: float | None = None,
    ) -> asyncio.Task[None]:
        """Schedule a coroutine and remember it.

        Args:
            coro: The coroutine to schedule.
            user_id: The user the task is linked to.
            thread_id: The thread the task is linked to.
            timeout: Unused here; mirrors the real signature.

        Returns:
            The scheduled task.
        """
        task = asyncio.create_task(coro)
        self.tasks.append(task)
        return task

    async def drain(self) -> None:
        """Await every scheduled task, so the archive reflects the writes."""
        pending = list(self.tasks)
        self.tasks.clear()
        if pending:
            await asyncio.gather(*pending)


class ForkHarness:
    """Real local storage wrapped by the archival decorator, plus its real archive."""

    def __init__(self, memory: InternalChromaLongConversationMemory, tasks: RecordingTaskManager, path: Path) -> None:
        """Build the wrapped storage for one test.

        Args:
            memory: The real archive the decorator will write to.
            tasks: The recording task manager standing in for the real one.
            path: Directory the local storage backend keeps its files in.
        """
        self.memory = memory
        self.tasks = tasks
        inner = LocalStorage(storage_path=str(path))
        self.db: Database = cast(Database, with_chroma_archival(cast(Any, memory))(cast(Any, inner)))

    async def seed(self, user_id: int, thread_id: int, messages: list[Message]) -> None:
        """Persist messages through the wrapped storage and await their archival.

        Args:
            user_id: The storage key of the conversation.
            thread_id: The message thread identifier.
            messages: Messages to append to the thread.
        """
        user = await self.db.get_or_create_user(user_id=user_id)
        for message in messages:
            await self.db.add_message(user=user, message=message, thread_id=thread_id)
        await self.tasks.drain()

    async def append(self, user_id: int, thread_id: int, message: Message) -> None:
        """Write one message through the wrapped storage and await its archival.

        Args:
            user_id: The storage key of the conversation.
            thread_id: The message thread identifier.
            message: The message to append.
        """
        user = await self.db.get_or_create_user(user_id=user_id)
        await self.db.add_message(user=user, message=message, thread_id=thread_id)
        await self.tasks.drain()

    async def stored_documents(self, user_id: int, thread_id: int) -> set[str]:
        """Return the documents the thread's archive currently holds.

        Args:
            user_id: The storage key of the conversation.
            thread_id: The message thread identifier.

        Returns:
            The set of archived documents of that thread's collection.
        """
        collection = await self.memory._get_or_create_collection(user_id=user_id, thread_id=thread_id)
        result = collection.get(include=["documents"])
        return set(result.get("documents") or [])


@pytest.fixture
def archive(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[InternalChromaLongConversationMemory]:
    """Yield a real embedded archive with a fresh client per test.

    Args:
        tmp_path: Per-test temporary directory.
        monkeypatch: Fixture restoring the patched settings afterwards.

    Yields:
        The archive instance under test.
    """
    monkeypatch.setattr(application_settings, "local_data_path", str(tmp_path / "chroma"))
    monkeypatch.setattr(application_settings, "batch_token_limit", BATCH_TOKEN_LIMIT)
    SingletonMeta._instances.pop(InternalChromaLongConversationMemory, None)
    memory = InternalChromaLongConversationMemory(embedding_function=HashEmbeddingFunction())
    yield memory
    SingletonMeta._instances.pop(InternalChromaLongConversationMemory, None)


@pytest.fixture
def harness(
    archive: InternalChromaLongConversationMemory, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> ForkHarness:
    """Yield the wrapped real storage together with a recording task manager.

    Args:
        archive: The real archive.
        tmp_path: Per-test temporary directory.
        monkeypatch: Fixture restoring the patched task manager afterwards.

    Returns:
        The harness the tests drive.
    """
    tasks = RecordingTaskManager()
    monkeypatch.setattr("chibi.memory.chroma.task_manager", tasks)
    return ForkHarness(memory=archive, tasks=tasks, path=tmp_path / "storage")


async def test_fork_leaves_the_destination_archive_empty(harness: ForkHarness) -> None:
    """The parent's archive is populated, the fork's is not, and lineage is recorded."""
    user_id, parent_thread, child_thread = 901, 11, 22
    await harness.seed(
        user_id,
        parent_thread,
        [Message(role="user", content=PARENT_QUESTION), Message(role="assistant", content=PARENT_ANSWER)],
    )
    assert await harness.stored_documents(user_id, parent_thread) == {PARENT_QUESTION, PARENT_ANSWER}

    await clone_thread_messages.__wrapped__(
        harness.db, storage_id=user_id, old_thread_id=parent_thread, new_thread_id=child_thread
    )

    assert await harness.stored_documents(user_id, child_thread) == set()
    assert await harness.stored_documents(user_id, parent_thread) == {PARENT_QUESTION, PARENT_ANSWER}
    lineage = await get_thread_lineage.__wrapped__(harness.db, storage_id=user_id, thread_id=child_thread)
    assert lineage is not None
    assert lineage.parent_thread_id == parent_thread
    assert lineage.boundary_message_id > 0


async def test_regular_messages_after_the_fork_are_still_archived(harness: ForkHarness) -> None:
    """Skipping the clones must not disable archival on the fork itself."""
    user_id, parent_thread, child_thread = 902, 12, 23
    await harness.seed(user_id, parent_thread, [Message(role="user", content=PARENT_QUESTION)])

    await clone_thread_messages.__wrapped__(
        harness.db, storage_id=user_id, old_thread_id=parent_thread, new_thread_id=child_thread
    )
    await harness.append(user_id, child_thread, Message(role="user", content=CHILD_QUESTION))

    assert await harness.stored_documents(user_id, child_thread) == {CHILD_QUESTION}
    assert await harness.stored_documents(user_id, parent_thread) == {PARENT_QUESTION}


async def test_fork_from_thread_zero_targets_the_unthreaded_parent_collection(harness: ForkHarness) -> None:
    """Thread 0's archive lives in ``user_{sid}`` and is left untouched by the fork."""
    user_id, child_thread = 903, 33
    assert harness.memory._get_collection_name(user_id=user_id, thread_id=0) == f"user_{user_id}"
    await harness.seed(user_id, 0, [Message(role="user", content=PARENT_QUESTION)])

    await clone_thread_messages.__wrapped__(harness.db, storage_id=user_id, old_thread_id=0, new_thread_id=child_thread)

    assert await harness.stored_documents(user_id, 0) == {PARENT_QUESTION}
    assert await harness.stored_documents(user_id, child_thread) == set()
    lineage = await get_thread_lineage.__wrapped__(harness.db, storage_id=user_id, thread_id=child_thread)
    assert lineage is not None
    assert lineage.parent_thread_id == 0
    assert lineage.boundary_message_id > 0

    await harness.append(user_id, child_thread, Message(role="user", content=CHILD_QUESTION))
    assert await harness.stored_documents(user_id, child_thread) == {CHILD_QUESTION}


async def test_sentinel_marked_message_reaches_storage_but_not_the_archive(harness: ForkHarness) -> None:
    """A sentinel-marked message is persisted as a row and skipped by the archiver."""
    user_id, thread_id = 904, 44

    await harness.append(
        user_id, thread_id, Message(role="user", content=CHILD_QUESTION, source=THREAD_FORK_CLONE_SOURCE)
    )

    assert await harness.stored_documents(user_id, thread_id) == set()
    user = await harness.db.get_or_create_user(user_id=user_id)
    stored = await harness.db.get_conversation_messages(user=user, thread_id=thread_id)
    assert [message.content for message in stored] == [CHILD_QUESTION]
