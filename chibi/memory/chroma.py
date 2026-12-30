"""ChromaDB memory implementation with batch metadata and context retrieval."""

import asyncio
import json
import os
import warnings
from datetime import datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, cast

import chromadb
from chromadb import Collection, EmbeddingFunction, Metadata, Where
from chromadb.api.models.AsyncCollection import AsyncCollection
from chromadb.api.types import Documents, Embeddings
from chromadb.config import Settings as ChromaSettings
from chromadb.errors import ChromaError
from chromadb.utils.embedding_functions import (
    GoogleGeminiEmbeddingFunction,
    JinaEmbeddingFunction,
    MistralEmbeddingFunction,
    OpenAIEmbeddingFunction,
    register_embedding_function,
)
from loguru import logger

from chibi.config import application_settings
from chibi.exceptions import (
    ChromaArchiveError,
    ChromaCollectionError,
    ChromaConnectionError,
    ChromaSearchError,
)
from chibi.memory.abstract import (
    EDGE_THRESHOLD,
    ArchiveState,
    LongConversationMemory,
    MemorySearchResult,
)
from chibi.models import COMPACTION_SEED_SOURCE, Message, User
from chibi.services.context_note import note_is_present, strip_context_note
from chibi.services.lock_manager import LockManager
from chibi.services.task_manager import task_manager
from chibi.storage.abstract import Database
from chibi.utils.ack_sentinel import is_pure_ack

if TYPE_CHECKING:
    from fastembed import TextEmbedding

FASTEMBED_DEFAULT_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

FASTEMBED_CACHE_PATH_ENV_VAR: str = "FASTEMBED_CACHE_PATH"

FASTEMBED_CACHE_DIR_DEFAULT: Path = Path.home() / ".cache" / "chibi" / "fastembed"


def _get_fastembed_cache_dir() -> str:
    """Resolve the persistent directory where fastembed keeps its model files.

    fastembed's own ``define_cache_dir`` ignores the ``FASTEMBED_CACHE_PATH``
    environment variable whenever an explicit ``cache_dir`` is passed, so this
    module has to read that variable itself.

    Returns:
        The ``FASTEMBED_CACHE_PATH`` value when it is set, otherwise the
        persistent per-user default cache directory.
    """
    return os.getenv(FASTEMBED_CACHE_PATH_ENV_VAR) or str(FASTEMBED_CACHE_DIR_DEFAULT)


class InternalChromaLongConversationMemory(LongConversationMemory):
    """ChromaDB implementation using embedded PersistentClient.

    This class uses ChromaDB's persistent client to store conversation history
    locally on disk. Supports context retrieval.

    Features:
        - Per-message persistence with batch metadata (batch_id, msg_pos, prev_batch_id)
        - Context retrieval (neighboring batches around semantic search hits)
        - No full scan required
        - Restart-safe: prev_batch_id is loaded from DB on first archive call
        - Per-thread batch: each thread_id has separate batch tracking
    """

    def __init__(self, embedding_function: EmbeddingFunction) -> None:
        """Initialize ChromaDB embedded client."""
        self.embedding_function = embedding_function
        self._client = chromadb.PersistentClient(
            path=application_settings.local_data_path,
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        # Per-(user, thread) archive state: tracks current batch metadata and token counts
        self._archive_state: dict[tuple[int, int], ArchiveState] = {}
        logger.info(f"ChromaDB: using embedded mode (persist: {application_settings.local_data_path})")

    async def _get_last_batch_id(self, user_id: int, thread_id: int = 0) -> str | None:
        """Get batch_id of the most recent message for this user+thread in ChromaDB.

        Filters to the last 7 days using the numeric, include=["metadatas"] to avoid pulling documents.

        Args:
            user_id: The user ID.
            thread_id: The thread ID.

        Returns:
            The most recent batch_id, or None if no recent messages or on error.
        """
        one_week_ago = (datetime.now() - timedelta(days=7)).timestamp()
        where_filter = cast(Where, {"timestamp_unix": {"$gte": one_week_ago}})

        try:
            collection = await self._get_or_create_collection(user_id=user_id, thread_id=thread_id)
            result = await asyncio.to_thread(
                collection.get,
                where=where_filter,
                include=["metadatas"],
            )
        except (ChromaError, ChromaCollectionError):
            logger.exception(f"Failed to get last batch_id for user {user_id}, thread {thread_id}")
            return None

        metadatas = result.get("metadatas")
        if not metadatas:
            return None
        latest = max(metadatas, key=lambda m: float(str(m.get("timestamp_unix", 0))))
        bid = latest.get("batch_id")
        return str(bid) if bid else None

    async def _get_or_create_collection(self, user_id: int, thread_id: int = 0) -> Collection:
        """Get or create a collection for user+thread.

        Args:
            user_id: The user ID.
            thread_id: The thread ID.

        Returns:
            ChromaDB collection instance.

        Raises:
            ChromaCollectionError: If chromadb fails, or the embedding function
                conflicts with the persisted collection.
        """
        collection_name = self._get_collection_name(user_id=user_id, thread_id=thread_id)
        try:
            return await asyncio.to_thread(
                self._client.get_or_create_collection,
                name=collection_name,
                embedding_function=self.embedding_function,
            )
        except (ChromaError, ValueError) as e:
            # chromadb raises a builtin ValueError (not ChromaError) when the
            # embedding function conflicts with the persisted collection.
            raise ChromaCollectionError(f"Failed to get or create collection '{collection_name}': {e}") from e

    async def _get_or_create_archive_state(self, user_id: int, thread_id: int = 0) -> ArchiveState:
        """Get or create per-(user, thread) archive state.

        On first call for a user+thread, queries ChromaDB for the last batch_id
        to enable proper batch chaining across restarts.

        Args:
            user_id: The user ID.
            thread_id: The thread ID.

        Returns:
            ArchiveState.

        Raises:
            ChromaCollectionError: If collection access fails.
        """
        key = (user_id, thread_id)
        if key not in self._archive_state:
            last_batch_id = await self._get_last_batch_id(user_id=user_id, thread_id=thread_id)
            self._archive_state[key] = ArchiveState(
                batch_id=self._generate_batch_id(),
                prev_batch_id=last_batch_id,
                next_msg_pos=0,
                token_count=0,
            )
        return self._archive_state[key]

    async def update_archive_state(self, user_id: int, thread_id: int, tokens_to_add: int) -> None:
        """Increment token count and message position; rotate batch on overflow.

        When the accumulated token count exceeds the configured batch limit,
        the current batch is sealed (prev_batch_id updated) and a new batch
        is started with zero counters.

        Args:
            user_id: The user ID.
            thread_id: The thread ID.
            tokens_to_add: Number of tokens to add to the current batch count.
        """
        state = await self._get_or_create_archive_state(user_id=user_id, thread_id=thread_id)
        state.token_count += tokens_to_add
        state.next_msg_pos += 1

        if state.token_count > self._get_batch_token_limit():
            state.prev_batch_id = state.batch_id
            state.batch_id = self._generate_batch_id()
            state.next_msg_pos = 0
            state.token_count = 0
        return None

    async def archive(self, user_id: int, messages: list[Message], thread_id: int = 0) -> None:
        """Archive messages to ChromaDB with batch metadata.

        Args:
            user_id: The user ID.
            messages: List of messages to archive.
            thread_id: Thread ID.

        Raises:
            ChromaArchiveError: If any message fails to archive.
        """
        if not messages:
            return None

        lock = await LockManager().get_lock(key=f"{user_id}:{thread_id}")
        async with lock:
            state = await self._get_or_create_archive_state(user_id=user_id, thread_id=thread_id)

            for msg in messages:
                msg_tokens = msg.estimate_tokens
                pos = state.next_msg_pos
                await self._archive_message(
                    msg=msg,
                    batch_id=state.batch_id,
                    msg_pos=pos,
                    prev_batch_id=state.prev_batch_id,
                    user_id=user_id,
                    thread_id=thread_id,
                )
                await self.update_archive_state(user_id=user_id, thread_id=thread_id, tokens_to_add=msg_tokens)
        return None

    async def _archive_message(
        self,
        msg: Message,
        batch_id: str,
        msg_pos: int,
        prev_batch_id: str | None,
        user_id: int,
        thread_id: int = 0,
    ) -> None:
        """Archive a single message to ChromaDB with batch metadata.

        Args:
            msg: Message to archive.
            batch_id: Current batch ID.
            msg_pos: Position of message within the batch.
            prev_batch_id: Previous batch ID.
            user_id: The user ID.
            thread_id: Thread ID.

        Raises:
            ChromaArchiveError: If the ChromaDB add operation fails.
        """
        now = datetime.now()
        metadata: Metadata = {
            "message_id": str(msg.id),
            "batch_id": batch_id,
            "msg_pos": msg_pos,
            "prev_batch_id": prev_batch_id or "",
            "thread_id": str(thread_id),
            "role": msg.role,
            "timestamp": now.isoformat(),
            "timestamp_unix": now.timestamp(),
        }

        try:
            collection = await self._get_or_create_collection(user_id=user_id, thread_id=thread_id)
            await asyncio.to_thread(
                collection.add,
                metadatas=[metadata],
                ids=[str(msg.id)],
                documents=[msg.content],
            )
            return None
        except (ChromaError, ChromaCollectionError) as e:
            logger.exception(f"Failed to archive message {msg.id}")
            raise ChromaArchiveError(f"Failed to archive message {msg.id}: {e}") from e

    async def search(self, user_id: int, query: str, n_results: int, thread_id: int = 0) -> list[MemorySearchResult]:
        """Search archived messages by semantic similarity.

        Performs semantic search first, then retrieves surrounding context
        from neighboring batches if the hit is near batch edges.

        Args:
            user_id: The user ID.
            query: Search query string.
            n_results: Max results for semantic search.
            thread_id: Thread ID.

        Returns:
            List of search results with context; empty list on error or no matches.
        """
        # Step 1: Semantic search (ChromaSearchError is treated as "no results", not a crash)
        hit = await self._semantic_search(user_id=user_id, query=query, n_results=n_results, thread_id=thread_id)
        if not hit:
            return []

        hit_batch_id = hit.batch_id
        hit_msg_pos = hit.msg_pos
        hit_prev_batch_id = hit.prev_batch_id

        if not hit_batch_id:
            return [
                MemorySearchResult(
                    content=hit.content,
                    role=hit.role,
                    timestamp=hit.timestamp,
                    message_id=hit.message_id,
                    batch_id=None,
                    msg_pos=None,
                    prev_batch_id=None,
                    thread_id=thread_id,
                )
            ]

        # Step 2: Get current batch
        context_messages = await self._get_batch_by_field(user_id=user_id, batch_id=hit_batch_id, thread_id=thread_id)
        current_batch_count = len(context_messages)

        # Near beginning: add previous batch (only if valid prev_batch_id exists)
        if current_batch_count > 0 and hit_msg_pos is not None and hit_msg_pos <= EDGE_THRESHOLD and hit_prev_batch_id:
            prev_batch = await self._get_batch_by_field(
                user_id=user_id, batch_id=hit_prev_batch_id, thread_id=thread_id
            )
            if prev_batch:
                context_messages = prev_batch + context_messages
                current_batch_count = len(context_messages)

        # Near end: use ACTUAL batch count
        if (
            hit_msg_pos is not None
            and current_batch_count > 0
            and hit_msg_pos >= current_batch_count - EDGE_THRESHOLD - 1
        ):
            next_batch = await self._get_batch_by_field(
                user_id=user_id,
                batch_id=hit_batch_id,
                field="prev_batch_id",
                thread_id=thread_id,
            )
            if next_batch:
                context_messages.extend(next_batch)

        # Sort by (batch_id, msg_pos) - UUID7 ensures chronological order
        context_messages.sort(key=lambda x: (x.batch_id or "", x.msg_pos or 0))
        return context_messages

    async def _semantic_search(
        self, user_id: int, query: str, n_results: int = 1, thread_id: int = 0
    ) -> MemorySearchResult | None:
        """Perform semantic search.

        Args:
            user_id: The user ID.
            query: Search query string.
            n_results: Max results.
            thread_id: Thread ID.

        Returns:
            Best matching MemorySearchResult or None if no hits.

        Raises:
            ChromaSearchError: If the search query fails.
        """
        try:
            collection = await self._get_or_create_collection(user_id=user_id, thread_id=thread_id)
            result = await asyncio.to_thread(
                collection.query,
                query_texts=[query],
                n_results=n_results,
            )
        except (ChromaError, ChromaCollectionError) as e:
            logger.exception(f"Semantic search failed for user {user_id}, thread {thread_id}")
            raise ChromaSearchError(f"Semantic search failed: {e}") from e

        documents = result.get("documents")
        metadatas = result.get("metadatas")

        if documents and metadatas and len(documents) > 0 and len(documents[0]) > 0:
            metadata = metadatas[0][0]
            return MemorySearchResult(
                content=documents[0][0],
                role=str(metadata.get("role", "")),
                timestamp=str(metadata.get("timestamp", "")),
                message_id=str(metadata.get("message_id", "")),
                batch_id=str(metadata.get("batch_id", "")),
                msg_pos=int(str(metadata.get("msg_pos", -1))),
                prev_batch_id=str(metadata.get("prev_batch_id", "")) or None,
                thread_id=int(str(metadata.get("thread_id", 0))),
            )
        return None

    async def _get_batch_by_field(
        self,
        user_id: int,
        batch_id: str,
        field: str = "batch_id",
        thread_id: int = 0,
    ) -> list[MemorySearchResult]:
        """Get all messages matching a batch-related metadata field.

        Args:
            user_id: The user ID.
            batch_id: Value to match against the metadata field.
            field: Metadata field name to filter by.
            thread_id: Thread ID.

        Returns:
            List of formatted search results; empty list on error or no matches.
        """
        try:
            collection = await self._get_or_create_collection(user_id=user_id, thread_id=thread_id)
            result = await asyncio.to_thread(
                collection.get,
                where={field: batch_id},
            )
        except (ChromaError, ChromaCollectionError):
            logger.exception(f"Failed to get batch {batch_id} (field={field}) for user {user_id}")
            return []

        return self._format_batch_results(result)

    async def delete_old(self, retention_days: int) -> None:
        """Delete archived messages older than retention_days.

        Args:
            retention_days: Number of days to retain messages.

        Raises:
            ChromaDeleteError: If cleanup fails.
        """
        cutoff = datetime.now() - timedelta(days=retention_days)

        # Outer guard: a failure listing collections must not crash the whole job.
        try:
            collections = await asyncio.to_thread(self._client.list_collections)
        except ChromaError:
            logger.exception("Failed to list ChromaDB collections during retention cleanup")
            return

        for collection in [c for c in collections if c.name.startswith("user_")]:
            # Per-collection failure is isolated: one bad collection must not skip others.
            try:
                result = await asyncio.to_thread(collection.get)
                if not result:
                    continue

                ids = result.get("ids", [])
                metadatas = result.get("metadatas")
                to_delete = []
                if not metadatas:
                    continue
                for i, meta in enumerate(metadatas):
                    ts = str(meta.get("timestamp", ""))
                    try:
                        if ts and datetime.fromisoformat(ts) < cutoff:
                            to_delete.append(ids[i])
                    except (ValueError, TypeError):
                        pass

                if to_delete:
                    await asyncio.to_thread(collection.delete, ids=to_delete)
                    logger.info(f"Deleted {len(to_delete)} messages from {collection.name}")
            except ChromaError:
                logger.exception(f"Failed to clean up collection {collection.name}")
                continue

    async def delete_thread(self, user_id: int, thread_id: int = 0) -> None:
        """Delete all archived records of a thread from ChromaDB.

        A non-zero ``thread_id`` is required: the whole per-thread collection
        is removed. Calling with ``thread_id == 0`` is a no-op — a warning is
        logged and nothing is deleted. A missing collection is treated as
        nothing to delete.

        Args:
            user_id: The user ID.
            thread_id: Thread ID (required; 0 is a no-op).
        """
        if not thread_id:
            logger.warning(f"Thread deletion skipped: no thread_id provided (user_id={user_id})")
            return None
        collection_name = self._get_collection_name(user_id=user_id, thread_id=thread_id)
        try:
            await asyncio.to_thread(self._client.get_collection, name=collection_name)
        except (ChromaError, ValueError):
            logger.info(f"ChromaDB collection '{collection_name}' not found, nothing to delete")
            self._archive_state.pop((user_id, thread_id), None)
            return None

        try:
            await asyncio.to_thread(self._client.delete_collection, name=collection_name)
            logger.info(f"Deleted archived data of thread {thread_id} from ChromaDB collection '{collection_name}'")
        except ChromaError:
            logger.exception(f"Failed to delete thread {thread_id} data from ChromaDB collection '{collection_name}'")
            return None

        self._archive_state.pop((user_id, thread_id), None)


class ExternalChromaLongConversationMemory(LongConversationMemory):
    """ChromaDB implementation using AsyncHttpClient (asynchronous).

    Same features as InternalChromaLongConversationMemory but uses
    async HTTP client for external ChromaDB server.

    Features:
        - Per-message persistence with batch metadata (batch_id, msg_pos, prev_batch_id)
        - Context retrieval (neighboring batches around semantic search hits)
        - No full scan required
        - Restart-safe: prev_batch_id is loaded from DB on first archive call
        - Per-thread batch: each thread_id has separate batch tracking
    """

    def __init__(self, embedding_function: EmbeddingFunction) -> None:
        """Initialize ChromaDB async client for external server."""
        self._client: chromadb.AsyncClientAPI | None = None
        self.embedding_function = embedding_function
        # Per-(user, thread) archive state
        self._archive_state: dict[tuple[int, int], ArchiveState] = {}
        logger.info(
            f"ChromaDB: using async external mode ("
            f"{application_settings.chroma_host}:{application_settings.chroma_port})"
        )

    async def _get_last_batch_id(self, user_id: int, thread_id: int = 0) -> str | None:
        """Get batch_id of the most recent message for this user+thread in ChromaDB.

        Filters to the last 7 days using the numeric timestamp_unix field.

        Args:
            user_id: The user ID.
            thread_id: The thread ID.

        Returns:
            The most recent batch_id, or None if no recent messages or on error.
        """
        one_week_ago = (datetime.now() - timedelta(days=7)).timestamp()
        where_filter = cast(Where, {"timestamp_unix": {"$gte": one_week_ago}})

        try:
            collection = await self._get_or_create_collection(user_id=user_id, thread_id=thread_id)
            result = await collection.get(
                where=where_filter,
                include=["metadatas"],
            )
        except (ChromaError, ChromaCollectionError):
            logger.exception(f"Failed to get last batch_id for user {user_id}, thread {thread_id}")
            return None

        metadatas = result.get("metadatas")
        if not metadatas:
            return None
        latest = max(
            metadatas,
            key=lambda m: float(str(m.get("timestamp_unix", 0))),
        )
        bid = latest.get("batch_id")
        return str(bid) if bid else None

    async def _get_client(self) -> chromadb.AsyncClientAPI:
        """Get or create async client (lazy initialization)."""
        if self._client is None:
            try:
                self._client = await chromadb.AsyncHttpClient(
                    host=application_settings.chroma_host,
                    port=application_settings.chroma_port,
                )
            except ChromaError as e:
                raise ChromaConnectionError(
                    f"Failed to connect to ChromaDB at "
                    f"{application_settings.chroma_host}:{application_settings.chroma_port}: {e}"
                ) from e
        return self._client

    async def _get_or_create_collection(self, user_id: int, thread_id: int = 0) -> AsyncCollection:
        """Get or create collection for user+thread.

        Args:
            user_id: The user ID.
            thread_id: The thread ID.

        Returns:
            ChromaDB async collection instance.

        Raises:
            ChromaCollectionError: If chromadb fails, or the embedding function
                conflicts with the persisted collection.
        """
        collection_name = self._get_collection_name(user_id=user_id, thread_id=thread_id)
        client = await self._get_client()
        try:
            return await client.get_or_create_collection(
                name=collection_name,
                embedding_function=self.embedding_function,
            )
        except (ChromaError, ValueError) as e:
            # chromadb raises a builtin ValueError (not ChromaError) when the
            # embedding function conflicts with the persisted collection.
            raise ChromaCollectionError(f"Failed to get or create collection '{collection_name}': {e}") from e

    async def archive(self, user_id: int, messages: list[Message], thread_id: int = 0) -> None:
        """Archive messages to ChromaDB with batch metadata."""
        if not messages:
            return None

        lock = await LockManager().get_lock(key=f"{user_id}:{thread_id}")
        async with lock:
            key = (user_id, thread_id)
            if key not in self._archive_state:
                last_batch_id = await self._get_last_batch_id(user_id=user_id, thread_id=thread_id)
                self._archive_state[key] = ArchiveState(
                    batch_id=self._generate_batch_id(),
                    prev_batch_id=last_batch_id,
                    next_msg_pos=0,
                    token_count=0,
                )

            state = self._archive_state[key]
            batch_limit = self._get_batch_token_limit()

            for msg in messages:
                msg_tokens = msg.estimate_tokens
                pos = state.next_msg_pos
                await self._archive_message(
                    msg=msg,
                    batch_id=state.batch_id,
                    msg_pos=pos,
                    prev_batch_id=state.prev_batch_id,
                    user_id=user_id,
                    thread_id=thread_id,
                )
                state.token_count += msg_tokens
                state.next_msg_pos += 1

                if state.token_count > batch_limit:
                    state.prev_batch_id = state.batch_id
                    state.batch_id = self._generate_batch_id()
                    state.next_msg_pos = 0
                    state.token_count = 0
        return None

    async def _archive_message(
        self,
        msg: Message,
        batch_id: str,
        msg_pos: int,
        prev_batch_id: str | None,
        user_id: int,
        thread_id: int = 0,
    ) -> None:
        """Archive a single message to ChromaDB with batch metadata.

        Args:
            msg: Message to archive.
            batch_id: Current batch ID.
            msg_pos: Position of message within the batch.
            prev_batch_id: Previous batch ID (for context retrieval).
            user_id: The user ID.
            thread_id: Thread ID.

        Raises:
            ChromaArchiveError: If the ChromaDB add operation fails.
        """
        now = datetime.now()
        metadata: Metadata = {
            "message_id": str(msg.id),
            "batch_id": batch_id,
            "msg_pos": msg_pos,
            "prev_batch_id": prev_batch_id or "",
            "thread_id": str(thread_id),
            "role": msg.role,
            "timestamp": now.isoformat(),
            "timestamp_unix": now.timestamp(),
        }

        try:
            collection = await self._get_or_create_collection(user_id=user_id, thread_id=thread_id)
            await collection.add(
                metadatas=[metadata],
                ids=[str(msg.id)],
                documents=[msg.content],
            )
            logger.debug(f"Archived message {msg.id} in batch {batch_id} at pos {msg_pos}")
        except (ChromaError, ChromaCollectionError) as e:
            logger.exception(f"Failed to archive message {msg.id}")
            raise ChromaArchiveError(f"Failed to archive message {msg.id}: {e}") from e

    async def search(self, user_id: int, query: str, n_results: int, thread_id: int = 0) -> list[MemorySearchResult]:
        """Search archived messages with context retrieval."""
        try:
            hit = await self._semantic_search(user_id=user_id, query=query, n_results=n_results, thread_id=thread_id)
        except ChromaSearchError:
            return []

        if not hit:
            return []

        hit_batch_id = hit.batch_id
        hit_msg_pos = hit.msg_pos
        hit_prev_batch_id = hit.prev_batch_id

        if not hit_batch_id:
            return [
                MemorySearchResult(
                    content=hit.content,
                    role=hit.role,
                    timestamp=hit.timestamp,
                    message_id=hit.message_id,
                    batch_id=None,
                    msg_pos=None,
                    prev_batch_id=None,
                    thread_id=thread_id,
                )
            ]

        context_messages = await self._get_batch_by_id(user_id=user_id, batch_id=hit_batch_id, thread_id=thread_id)
        current_batch_count = len(context_messages)

        if current_batch_count > 0 and hit_msg_pos is not None and hit_msg_pos <= EDGE_THRESHOLD and hit_prev_batch_id:
            prev_batch = await self._get_batch_by_prev_id(
                user_id=user_id, prev_batch_id=hit_prev_batch_id, thread_id=thread_id
            )
            if prev_batch:
                context_messages = prev_batch + context_messages
                current_batch_count = len(context_messages)

        if (
            hit_msg_pos is not None
            and current_batch_count > 0
            and hit_msg_pos >= current_batch_count - EDGE_THRESHOLD - 1
        ):
            next_batch = await self._get_next_batch(user_id=user_id, current_batch_id=hit_batch_id, thread_id=thread_id)
            if next_batch:
                context_messages.extend(next_batch)

        context_messages.sort(key=lambda x: (x.batch_id or "", x.msg_pos or 0))
        return context_messages

    async def _semantic_search(
        self, user_id: int, query: str, n_results: int = 1, thread_id: int = 0
    ) -> MemorySearchResult | None:
        """Perform semantic search against archived messages.

        Args:
            user_id: The user ID.
            query: Search query string.
            n_results: Max results (only top hit used).
            thread_id: Thread ID.

        Returns:
            Best matching MemorySearchResult or None if no hits.

        Raises:
            ChromaSearchError: If the search query fails.
        """
        try:
            collection = await self._get_or_create_collection(user_id=user_id, thread_id=thread_id)
            result = await collection.query(
                query_texts=[query],
                n_results=1,
            )
        except (ChromaError, ChromaCollectionError) as e:
            logger.exception(f"Semantic search failed for user {user_id}, thread {thread_id}")
            raise ChromaSearchError(f"Semantic search failed: {e}") from e

        documents = result.get("documents")
        metadatas = result.get("metadatas")

        if documents and metadatas and len(documents) > 0 and len(documents[0]) > 0:
            metadata = metadatas[0][0]
            return MemorySearchResult(
                content=documents[0][0],
                role=str(metadata.get("role", "")),
                timestamp=str(metadata.get("timestamp", "")),
                message_id=str(metadata.get("message_id", "")),
                batch_id=str(metadata.get("batch_id", "")),
                msg_pos=int(str(metadata.get("msg_pos", -1))),
                prev_batch_id=str(metadata.get("prev_batch_id", "")) or None,
                thread_id=int(str(metadata.get("thread_id", 0))),
            )
        return None

    async def _get_batch_by_id(self, user_id: int, batch_id: str, thread_id: int = 0) -> list[MemorySearchResult]:
        """Get all messages in a batch by batch_id.

        Args:
            user_id: The user ID.
            batch_id: Batch ID to retrieve.
            thread_id: Thread ID.

        Returns:
            List of MemorySearchResult objects; empty list on error or no matches.
        """
        try:
            collection = await self._get_or_create_collection(user_id=user_id, thread_id=thread_id)
            result = await collection.get(where={"batch_id": batch_id})
        except (ChromaError, ChromaCollectionError):
            logger.exception(f"Failed to get batch {batch_id} for user {user_id}")
            return []
        return self._format_batch_results(result)

    async def _get_batch_by_prev_id(
        self, user_id: int, prev_batch_id: str, thread_id: int = 0
    ) -> list[MemorySearchResult]:
        """Get a batch by its prev_batch_id.

        Args:
            user_id: The user ID.
            prev_batch_id: Previous batch ID to search for.
            thread_id: Thread ID.

        Returns:
            List of MemorySearchResult objects; empty list if not found.
        """
        return await self._get_batch_by_id(user_id=user_id, batch_id=prev_batch_id, thread_id=thread_id)

    async def _get_next_batch(
        self, user_id: int, current_batch_id: str, thread_id: int = 0
    ) -> list[MemorySearchResult]:
        """Get the batch that follows the current one.

        Args:
            user_id: The user ID.
            current_batch_id: Current batch ID to find successor for.
            thread_id: Thread ID.

        Returns:
            List of MemorySearchResult objects; empty list if not found.
        """
        try:
            collection = await self._get_or_create_collection(user_id=user_id, thread_id=thread_id)
            result = await collection.get(where={"prev_batch_id": current_batch_id})
        except (ChromaError, ChromaCollectionError):
            logger.exception(f"Failed to get next batch after {current_batch_id} for user {user_id}")
            return []
        return self._format_batch_results(result)

    async def delete_old(self, retention_days: int) -> None:
        """Delete archived messages older than retention_days.

        Args:
            retention_days: Number of days to retain messages.

        Raises:
            ChromaDeleteError: If cleanup fails.
        """
        cutoff = datetime.now() - timedelta(days=retention_days)

        # Outer guard: a failure listing collections must not crash the whole job.
        try:
            client = await self._get_client()
            collections = await client.list_collections()
        except ChromaError:
            logger.exception("Failed to list ChromaDB collections during retention cleanup")
            return

        for collection in [c for c in collections if c.name.startswith("user_")]:
            # Per-collection failure is isolated: one bad collection must not skip others.
            try:
                result = await collection.get()
                if not result:
                    continue

                ids = result.get("ids", [])
                metadatas = result.get("metadatas", [])
                to_delete = []
                if not metadatas:
                    continue
                for i, meta in enumerate(metadatas):
                    ts = str(meta.get("timestamp", ""))
                    try:
                        if ts and datetime.fromisoformat(ts) < cutoff:
                            to_delete.append(ids[i])
                    except (ValueError, TypeError):
                        pass

                if to_delete:
                    await collection.delete(ids=to_delete)
                    logger.info(f"Deleted {len(to_delete)} messages from {collection.name}")
            except ChromaError:
                logger.exception(f"Failed to clean up collection {collection.name}")
                continue

    async def delete_thread(self, user_id: int, thread_id: int = 0) -> None:
        """Delete all archived records of a thread from ChromaDB.

        A non-zero ``thread_id`` is required: the whole per-thread collection
        is removed. Calling with ``thread_id == 0`` is a no-op — a warning is
        logged and nothing is deleted. A missing collection is treated as
        nothing to delete.

        Args:
            user_id: The user ID.
            thread_id: Thread ID (required; 0 is a no-op).
        """
        if not thread_id:
            logger.warning(f"Thread deletion skipped: no thread_id provided (user_id={user_id})")
            return None
        client = await self._get_client()
        collection_name = self._get_collection_name(user_id=user_id, thread_id=thread_id)
        try:
            await client.get_collection(name=collection_name)
        except (ChromaError, ValueError):
            logger.info(f"ChromaDB collection '{collection_name}' not found, nothing to delete")
            self._archive_state.pop((user_id, thread_id), None)
            return None

        try:
            await client.delete_collection(name=collection_name)
            logger.info(f"Deleted archived data of thread {thread_id} from ChromaDB collection '{collection_name}'")
        except ChromaError:
            logger.exception(f"Failed to delete thread {thread_id} data from ChromaDB collection '{collection_name}'")
            return None

        self._archive_state.pop((user_id, thread_id), None)


@register_embedding_function
class FastEmbedEmbeddingFunction(EmbeddingFunction):
    """ChromaDB-compatible EmbeddingFunction backed by qdrant/fastembed.

    fastembed ships pure-Python wheels and bundles its own onnxruntime, so it
    installs on macOS (Apple silicon), Linux (x86_64 and arm64) and Windows,
    platforms where chromadb's ``DefaultEmbeddingFunction`` cannot be
    installed.

    Implements the chromadb 1.5+ embedding-function protocol (static ``name()``,
    instance ``get_config()``, static ``build_from_config()``) so that chromadb
    persists the EF as ``known`` instead of ``legacy``. Legacy EFs break
    EF-conflict validation on ``get_or_create_collection`` and cannot
    round-trip their configuration.

    ``fastembed`` is an optional dependency, imported lazily in ``__init__``.
    If it is missing, :func:`create_memory` disables semantic memory instead of
    falling back to another embedding model: vectors from different models are
    incompatible.

    The ONNX model is cached in a persistent per-user directory
    (``~/.cache/chibi/fastembed``), not in the system temp directory, which the
    OS may wipe at any time and thereby break semantic memory. The
    ``FASTEMBED_CACHE_PATH`` environment variable overrides that location.
    """

    def __init__(self, model_name: str = FASTEMBED_DEFAULT_MODEL) -> None:
        """Initialize the embedding function without loading the ONNX model.

        Args:
            model_name: fastembed model identifier used for embedding texts.
        """
        from fastembed import TextEmbedding  # fastembed is an optional dep

        # Only resolve the TextEmbedding class here; the ONNX model loads
        # lazily in _get_model. chromadb calls build_from_config(get_config())
        # on every get_or_create_collection, so an eager model load in
        # __init__ would cost ~0.3 s per archived message / semantic search.
        self._text_embedding_cls = TextEmbedding
        self._model: TextEmbedding | None = None
        self._model_name = model_name

    def _get_model(self) -> "TextEmbedding":
        """Construct the fastembed model on first use, then reuse it.

        Returns:
            The lazily created fastembed model instance.
        """
        if self._model is None:
            # fastembed 0.9+ embeds with mean pooling, the upstream-canonical
            # behavior for this model, so stored embeddings stay compatible.
            # The filter suppresses the "now uses mean pooling instead of CLS
            # embedding" notice that fastembed versions before 0.9.1 printed
            # here.
            with warnings.catch_warnings():
                warnings.filterwarnings(
                    "ignore",
                    message=r".*now uses mean pooling instead of CLS embedding.*",
                    category=UserWarning,
                )
                self._model = self._text_embedding_cls(
                    model_name=self._model_name,
                    cache_dir=_get_fastembed_cache_dir(),
                )
        return self._model

    @staticmethod
    def name() -> str:
        """Return the persisted embedding-function name known to chromadb.

        Returns:
            The name chromadb persists for this embedding function.
        """
        return "fastembed"

    def get_config(self) -> dict[str, Any]:
        """Return a serializable configuration for the embedding function.

        Returns:
            Configuration consumed by :meth:`build_from_config`.
        """
        return {"model_name": self._model_name}

    @staticmethod
    def build_from_config(config: dict[str, Any]) -> "FastEmbedEmbeddingFunction":
        """Rebuild the embedding function from :meth:`get_config` output.

        Args:
            config: Configuration produced by :meth:`get_config`.

        Returns:
            A new embedding function built from the persisted configuration.
        """
        return FastEmbedEmbeddingFunction(model_name=config["model_name"])

    def __call__(self, input: Documents) -> Embeddings:
        """Embed the given documents with the fastembed model.

        Args:
            input: Documents to embed.

        Returns:
            Embedding vectors as plain lists (chromadb expects lists, while
            fastembed yields numpy arrays).
        """
        return [vec.tolist() for vec in self._get_model().embed(input)]


def create_memory() -> LongConversationMemory | None:
    """Create a memory instance based on ChromaDB configuration.

    Returns:
        A memory instance, or None if ChromaDB is not configured or the
        configured embedding function is unavailable.
    """
    if not application_settings.is_chroma_configured:
        logger.info("ChromaDB not configured, semantic memory disabled")
        return None

    embedding_function: EmbeddingFunction
    model = application_settings.embedding_model
    match application_settings.embedding_function:
        case "GEMINI":
            embedding_function = (
                GoogleGeminiEmbeddingFunction(model_name=model) if model else GoogleGeminiEmbeddingFunction()
            )
        case "OPENAI":
            embedding_function = OpenAIEmbeddingFunction(
                api_key_env_var="OPENAI_API_KEY", model_name=model or "text-embedding-3-small"
            )
        case "MISTRALAI":
            embedding_function = MistralEmbeddingFunction(
                api_key_env_var="MISTRALAI_API_KEY",
                model=model or "mistral-embed",
            )
        case "JINA":
            embedding_function = JinaEmbeddingFunction(
                api_key_env_var="JINA_API_KEY", model_name=model or "jina-embeddings-v5-omni-small"
            )
        case "LOCAL":
            # Constructing the EF only imports fastembed; the ONNX model loads
            # on the first embed() call (see FastEmbedEmbeddingFunction._get_model).
            try:
                embedding_function = FastEmbedEmbeddingFunction(model_name=model or FASTEMBED_DEFAULT_MODEL)
            except ImportError as e:
                # No fallback: switching embedding models would produce vectors
                # incompatible with existing collections.
                logger.error(
                    "The LOCAL embedding function requires the optional 'fastembed' "
                    f"package, which is unavailable: {e}. Refusing to fall back to a "
                    "different embedding model (it would corrupt the vector space of "
                    "existing collections). Install fastembed (e.g. `pip install "
                    "fastembed`) or configure a remote provider (OPENAI, GEMINI, "
                    "MISTRALAI, JINA). Semantic memory is DISABLED."
                )
                return None
        case _:
            # Unreachable with a validated Literal config; refuse instead of
            # constructing a default EF.
            logger.error(
                f"Unknown embedding function '{application_settings.embedding_function}' "
                "(valid values: LOCAL, OPENAI, GEMINI, MISTRALAI, JINA). Refusing to "
                "fall back to the default embedding function (silently switching "
                "embedding models corrupts the vector space of existing collections). "
                "Semantic memory is DISABLED."
            )
            return None

    try:
        conversation_memory: LongConversationMemory
        if application_settings.chroma_host:
            conversation_memory = ExternalChromaLongConversationMemory(embedding_function=embedding_function)
        else:
            conversation_memory = InternalChromaLongConversationMemory(embedding_function=embedding_function)

        logger.info("Semantic memory initialized successfully")
        return conversation_memory

    except ChromaError as e:
        logger.error(f"Failed to initialize ChromaDB: {e}")

    return None


def with_chroma_archival(long_conv_memory: LongConversationMemory | None) -> Callable:
    """Decorator: wrap a Database instance so that add_message also archives to ChromaDB.

    Archival is dispatched fire-and-forget via task_manager, so a ChromaDB
    failure never breaks the primary write path. The original add_message is
    bound once at decoration time (not looked up on self.inner per call) to
    avoid recursion and keep the closure cheap.

    Args:
        long_conv_memory: The ChromaDB memory backend, or None to return the storage unchanged.

    Returns:
        A function that takes a Database and returns the (possibly wrapped) Database.
    """
    if long_conv_memory is None:
        return lambda storage: storage

    def wrap(storage: Database) -> Database:
        original_add_message = storage.add_message

        async def add_message(user: User, message: Message, ttl: int | None = None, thread_id: int = 0) -> None:
            # Strip-on-write for the volatile context note: the note is
            # attached to the converted provider payload per request and must
            # never reach stored history or the archive. This boundary covers
            # every storage backend and the archiver at once. The original
            # Message object is never mutated: a cleaned copy is written and
            # archived instead, so the caller's in-memory list keeps the
            # attachment-free content it owns. Clean input passes through
            # byte-for-byte unchanged.
            content = message.content
            if content and note_is_present(content):
                cleaned = strip_context_note(content)
                if cleaned != content:
                    message = message.model_copy(update={"content": cleaned})
            await original_add_message(user=user, message=message, ttl=ttl, thread_id=thread_id)
            if message.role not in ("user", "assistant"):
                return None
            if any((message.tool_name, message.tool_calls, message.tool_call_id)):
                return None
            # Private CoT (ack_silently turns) is never archived: long-term
            # memory is a render-time consumer, so hidden content must not be
            # laundered into it. The row itself stays in the primary storage.
            if message.visibility == "hidden":
                return None
            # Compaction seeds are re-inserted into the thread on every
            # compaction event with fresh IDs, and the archive metadata
            # stores no message source, so archived seed copies can neither
            # be recognized nor deduped: they would pile up in the permanent
            # memory and shadow genuine hits in the top-1 read path. The
            # already-archived copies age out through the natural TTL. The
            # row itself stays in the primary storage.
            if message.source == COMPACTION_SEED_SOURCE:
                return None

            if message.role == "user":
                try:
                    content = json.loads(message.content)
                    if isinstance(content, dict) and content.get("type") == "tool response":
                        return None

                    snippet = (
                        content.get("prompt", message.content) if isinstance(content, dict) else message.content
                    )[:50]
                except (json.JSONDecodeError, TypeError):
                    snippet = str(message.content)[:50]
            else:
                snippet = message.content[:50]
            if is_pure_ack(snippet):
                return None
            if not snippet:
                return None
            logger.debug(f"Scheduling archival of message {message.id} for user {user.id}. Message: {snippet}")
            task_manager.run_task(
                long_conv_memory.archive(user_id=user.id, messages=[message], thread_id=thread_id), user_id=user.id
            )
            return None

        setattr(storage, "add_message", add_message)
        return storage

    return wrap


memory: LongConversationMemory | None = create_memory()
