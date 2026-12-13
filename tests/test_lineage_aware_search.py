"""Tests for lineage-aware semantic search across forked thread collections.

``search`` accepts a chain of scopes ``(collection, boundary)``: the current
thread's collection is searched without a filter, ancestor collections are
filtered at their fork boundary (``message_id_num <= boundary``, with legacy
documents lacking the numeric field included unconditionally), hits are merged
by distance and deduplicated by message id, and a global fallback over the
user's other thread collections kicks in when the lineage chain comes up short.

The internal-backend groups run against a real embedded ChromaDB whose
embedding function is a deterministic content hash, so no model is downloaded
and the boundary filter semantics are exercised for real. The external-backend
group mocks the async client and verifies the wire-level where filters and
collection enumeration.
"""

import hashlib
from collections.abc import Iterator
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import AsyncMock

import pytest
from chromadb import EmbeddingFunction
from chromadb.api.types import Documents, Embeddings
from chromadb.errors import NotFoundError

from chibi.config import application_settings
from chibi.memory.abstract import SearchScope
from chibi.memory.chroma import (
    ExternalChromaLongConversationMemory,
    InternalChromaLongConversationMemory,
)
from chibi.models import Message
from chibi.utils.app import SingletonMeta

USER_ID = 501
BATCH_TOKEN_LIMIT = 1_000_000
EMBEDDING_DIMENSION = 16

PARENT_BEFORE_FORK = "parent bicycle maintenance tips"
PARENT_AFTER_FORK = "parent zeppelin post-fork secret"
CHILD_NOTE = "child red bicycle notes"
CHILD_NEIGHBOR = "child neighbor red bicycle"
PARENT_NEIGHBOR = "parent neighbor red bicycle context"
UNRELATED = "totally unrelated kitchenware chatter"
FALLBACK_HIT = "quantum entanglement experiment notes"
LEGACY_DOC = "ancient wisdom without numeric ids"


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
        return "test-lineage-content-hash"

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

    def __call__(self, input: Documents) -> Embeddings:  # noqa: A002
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


@pytest.fixture
def archive(tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> Iterator[InternalChromaLongConversationMemory]:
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
    yield InternalChromaLongConversationMemory(embedding_function=HashEmbeddingFunction())
    SingletonMeta._instances.pop(InternalChromaLongConversationMemory, None)


async def seed(
    memory: InternalChromaLongConversationMemory,
    user_id: int,
    thread_id: int,
    messages: list[tuple[int, str]],
    batch_id: str = "b1",
    prev_batch_id: str | None = None,
) -> None:
    """Archive messages with explicit ids into a thread's collection.

    Args:
        memory: The archive under test.
        user_id: The storage key of the conversation.
        thread_id: The message thread identifier.
        messages: ``(id, content)`` pairs to archive.
        batch_id: Batch label used for every message of the call.
        prev_batch_id: Previous batch label recorded on every message.
    """
    for pos, (message_id, content) in enumerate(messages):
        await memory._archive_message(
            msg=Message(id=message_id, role="user", content=content),
            batch_id=batch_id,
            msg_pos=pos,
            prev_batch_id=prev_batch_id,
            user_id=user_id,
            thread_id=thread_id,
        )


def collection_name(user_id: int, thread_id: int) -> str:
    """Build the ChromaDB collection name of a thread.

    Args:
        user_id: The storage key of the conversation.
        thread_id: The message thread identifier (0 = unthreaded).

    Returns:
        The collection name.
    """
    return f"user_{user_id}" if thread_id == 0 else f"user_{user_id}_thread_{thread_id}"


def message_ids(results: list[Any]) -> list[str]:
    """Extract the message ids of search results.

    Args:
        results: Search results.

    Returns:
        The list of message ids in result order.
    """
    return [result.message_id for result in results]


def contents(results: list[Any]) -> set[str]:
    """Extract the document contents of search results.

    Args:
        results: Search results.

    Returns:
        The set of document contents.
    """
    return {result.content for result in results}


class TestInternalBoundaryFilter:
    """Fork boundary filtering over a real embedded ChromaDB."""

    async def test_ancestor_hits_are_limited_to_the_fork_boundary(
        self, archive: InternalChromaLongConversationMemory
    ) -> None:
        """Parent messages archived after the fork boundary stay invisible."""
        await seed(archive, USER_ID, thread_id=10, messages=[(100, PARENT_BEFORE_FORK)])
        await seed(archive, USER_ID, thread_id=10, messages=[(200, PARENT_AFTER_FORK)], batch_id="b2")
        await seed(archive, USER_ID, thread_id=20, messages=[(300, CHILD_NOTE)])

        results = await archive.search(
            user_id=USER_ID,
            query=PARENT_BEFORE_FORK,
            n_results=5,
            thread_id=20,
            scope_chain=[(collection_name(USER_ID, 10), 150)],
        )

        assert PARENT_BEFORE_FORK in contents(results)
        assert PARENT_AFTER_FORK not in contents(results)

    async def test_no_boundary_sees_the_whole_ancestor_collection(
        self, archive: InternalChromaLongConversationMemory
    ) -> None:
        """A ``None`` boundary searches the ancestor collection unfiltered."""
        await seed(archive, USER_ID, thread_id=10, messages=[(100, PARENT_BEFORE_FORK)])
        await seed(archive, USER_ID, thread_id=10, messages=[(200, PARENT_AFTER_FORK)], batch_id="b2")

        results = await archive.search(
            user_id=USER_ID,
            query=PARENT_AFTER_FORK,
            n_results=5,
            thread_id=20,
            scope_chain=[(collection_name(USER_ID, 10), None)],
        )

        assert PARENT_AFTER_FORK in contents(results)

    async def test_legacy_documents_without_numeric_field_are_included_unconditionally(
        self, archive: InternalChromaLongConversationMemory
    ) -> None:
        """Documents archived before ``message_id_num`` bypass the boundary."""
        await seed(archive, USER_ID, thread_id=10, messages=[(100, PARENT_BEFORE_FORK)])
        collection = await archive._get_or_create_collection(user_id=USER_ID, thread_id=10)
        collection.add(
            ids=["legacy-1"],
            documents=[LEGACY_DOC],
            metadatas=[
                {
                    "message_id": "legacy-1",
                    "batch_id": "",
                    "msg_pos": 0,
                    "prev_batch_id": "",
                    "thread_id": "10",
                    "role": "user",
                    "timestamp": "2020-01-01T00:00:00",
                }
            ],
        )

        # Boundary 0 excludes every numeric id, yet the legacy doc must pass.
        results = await archive.search(
            user_id=USER_ID,
            query=LEGACY_DOC,
            n_results=5,
            thread_id=20,
            scope_chain=[(collection_name(USER_ID, 10), 0)],
        )

        assert LEGACY_DOC in contents(results)
        assert PARENT_BEFORE_FORK not in contents(results)

    async def test_boundary_filter_applies_per_scope_not_to_current_collection(
        self, archive: InternalChromaLongConversationMemory
    ) -> None:
        """The current thread's own collection is never boundary-filtered."""
        await seed(archive, USER_ID, thread_id=10, messages=[(100, PARENT_BEFORE_FORK)])
        await seed(archive, USER_ID, thread_id=20, messages=[(300, CHILD_NOTE)])

        results = await archive.search(
            user_id=USER_ID,
            query=CHILD_NOTE,
            n_results=5,
            thread_id=20,
            scope_chain=[(collection_name(USER_ID, 10), 0)],
        )

        assert CHILD_NOTE in contents(results)


class TestInternalMergeAndDedup:
    """Merging, deduplication and the n_results cap."""

    async def test_duplicate_message_id_across_scopes_is_returned_once(
        self, archive: InternalChromaLongConversationMemory
    ) -> None:
        """The same message id present in two collections appears a single time."""
        await seed(archive, USER_ID, thread_id=10, messages=[(777, PARENT_BEFORE_FORK)])
        await seed(archive, USER_ID, thread_id=20, messages=[(777, PARENT_BEFORE_FORK)])

        results = await archive.search(
            user_id=USER_ID,
            query=PARENT_BEFORE_FORK,
            n_results=5,
            thread_id=20,
            scope_chain=[(collection_name(USER_ID, 10), None)],
        )

        assert message_ids(results).count("777") == 1

    async def test_merged_hits_are_capped_at_n_results(self, archive: InternalChromaLongConversationMemory) -> None:
        """No more than ``n_results`` merged semantic hits are returned."""
        await seed(
            archive,
            USER_ID,
            thread_id=20,
            messages=[(1, "alpha one document"), (2, "alpha two document"), (3, "alpha three document")],
            batch_id="",
        )
        await seed(archive, USER_ID, thread_id=10, messages=[(100, PARENT_BEFORE_FORK)], batch_id="")

        results = await archive.search(
            user_id=USER_ID,
            query="alpha one document",
            n_results=2,
            thread_id=20,
            scope_chain=[(collection_name(USER_ID, 10), None)],
        )

        # The exact-match hit plus one more, never more than n_results hits.
        assert len(results) == 2
        assert "alpha one document" in contents(results)


class TestInternalExpansion:
    """Batch expansion is confined to the current thread's collection."""

    async def test_batch_expansion_only_in_current_collection(
        self, archive: InternalChromaLongConversationMemory
    ) -> None:
        """Ancestor hits stay single results; only current hits pull their batch."""
        # Parent: hit at batch edge with a neighboring batch that must NOT be pulled.
        await seed(archive, USER_ID, thread_id=10, messages=[(50, PARENT_NEIGHBOR)], batch_id="pb0")
        parent_collection = await archive._get_or_create_collection(user_id=USER_ID, thread_id=10)
        parent_collection.add(
            ids=["100"],
            documents=[PARENT_BEFORE_FORK],
            metadatas=[
                {
                    "message_id": "100",
                    "message_id_num": 100,
                    "batch_id": "pb1",
                    "msg_pos": 0,
                    "prev_batch_id": "pb0",
                    "thread_id": "10",
                    "role": "user",
                    "timestamp": "2020-01-01T00:00:00",
                }
            ],
        )
        await seed(archive, USER_ID, thread_id=20, messages=[(300, CHILD_NOTE)])

        expansion_spy = AsyncMock(wraps=archive._expand_hit_context)
        archive._expand_hit_context = expansion_spy  # type: ignore[method-assign]

        results = await archive.search(
            user_id=USER_ID,
            query=PARENT_BEFORE_FORK,
            n_results=1,
            thread_id=20,
            scope_chain=[(collection_name(USER_ID, 10), 10**9)],
        )

        assert PARENT_BEFORE_FORK in contents(results)
        # The parent's neighboring batch was not expanded into the results.
        assert PARENT_NEIGHBOR not in contents(results)
        # No batch expansion ran at all: the only hit came from the ancestor.
        expansion_spy.assert_not_awaited()

    async def test_current_collection_hit_is_expanded_with_its_batch(
        self, archive: InternalChromaLongConversationMemory
    ) -> None:
        """A hit in the current collection still pulls its neighboring batches."""
        await seed(archive, USER_ID, thread_id=20, messages=[(10, CHILD_NEIGHBOR)], batch_id="cb0")
        await seed(archive, USER_ID, thread_id=20, messages=[(300, CHILD_NOTE)], batch_id="cb1", prev_batch_id="cb0")

        results = await archive.search(
            user_id=USER_ID,
            query=CHILD_NOTE,
            n_results=1,
            thread_id=20,
        )

        assert CHILD_NOTE in contents(results)
        # The hit sits at the batch edge (msg_pos 0), so the previous batch is pulled.
        assert CHILD_NEIGHBOR in contents(results)


class TestInternalScopeResolution:
    """Scope-chain normalization and missing collections."""

    async def test_missing_ancestor_collection_is_skipped_silently(
        self, archive: InternalChromaLongConversationMemory, tmp_path: Any
    ) -> None:
        """A nonexistent ancestor neither raises nor gets created."""
        await seed(archive, USER_ID, thread_id=20, messages=[(300, CHILD_NOTE)])

        results = await archive.search(
            user_id=USER_ID,
            query=CHILD_NOTE,
            n_results=5,
            thread_id=20,
            scope_chain=[(collection_name(USER_ID, 999), 100)],
        )

        assert CHILD_NOTE in contents(results)
        all_names = {c.name for c in archive._client.list_collections()}
        assert collection_name(USER_ID, 999) not in all_names

    async def test_plain_tuples_are_accepted_as_scope_chain(
        self, archive: InternalChromaLongConversationMemory
    ) -> None:
        """Scope chains built from plain ``(collection, boundary)`` tuples work."""
        await seed(archive, USER_ID, thread_id=10, messages=[(100, PARENT_BEFORE_FORK)])

        results = await archive.search(
            user_id=USER_ID,
            query=PARENT_BEFORE_FORK,
            n_results=5,
            thread_id=20,
            scope_chain=[(collection_name(USER_ID, 10), 10**9)],
        )

        assert PARENT_BEFORE_FORK in contents(results)

    async def test_duplicate_scope_collections_are_deduplicated(
        self, archive: InternalChromaLongConversationMemory
    ) -> None:
        """The same collection listed twice is searched once."""
        await seed(archive, USER_ID, thread_id=10, messages=[(100, PARENT_BEFORE_FORK)])
        scopes = archive._resolve_search_scopes(
            user_id=USER_ID,
            thread_id=20,
            scope_chain=[
                SearchScope(collection=collection_name(USER_ID, 10), boundary=10),
                SearchScope(collection=collection_name(USER_ID, 10), boundary=20),
            ],
        )

        assert len([scope for scope in scopes if scope.collection == collection_name(USER_ID, 10)]) == 1

    async def test_current_collection_is_always_searched_first(
        self, archive: InternalChromaLongConversationMemory
    ) -> None:
        """The resolver prepends the current collection when it is absent."""
        scopes = archive._resolve_search_scopes(
            user_id=USER_ID,
            thread_id=20,
            scope_chain=[SearchScope(collection=collection_name(USER_ID, 10), boundary=5)],
        )

        assert scopes[0].collection == collection_name(USER_ID, 20)
        assert scopes[0].boundary is None
        assert scopes[1] == SearchScope(collection=collection_name(USER_ID, 10), boundary=5)


class TestInternalGlobalFallback:
    """The global fallback over the user's other thread collections."""

    async def test_fallback_finds_hits_in_unsearched_user_collections(
        self, archive: InternalChromaLongConversationMemory
    ) -> None:
        """When the lineage chain comes up short, other collections are searched."""
        await seed(archive, USER_ID, thread_id=20, messages=[(300, UNRELATED)])
        await seed(archive, USER_ID, thread_id=10, messages=[(100, PARENT_BEFORE_FORK)])
        await seed(archive, USER_ID, thread_id=30, messages=[(400, FALLBACK_HIT)])

        # The chain yields 2 hits (< n_results=3), so the fallback must run and
        # pick up the document from the unsearched thread 30 collection.
        results = await archive.search(
            user_id=USER_ID,
            query=FALLBACK_HIT,
            n_results=3,
            thread_id=20,
            scope_chain=[(collection_name(USER_ID, 10), None)],
        )

        assert FALLBACK_HIT in contents(results)

    async def test_fallback_skips_foreign_users_collections(
        self, archive: InternalChromaLongConversationMemory
    ) -> None:
        """Collections of other users are never searched by the fallback."""
        await seed(archive, USER_ID, thread_id=20, messages=[(300, UNRELATED)])
        await seed(archive, 999, thread_id=40, messages=[(400, FALLBACK_HIT)])
        await seed(archive, USER_ID, thread_id=10, messages=[(100, PARENT_BEFORE_FORK)])

        results = await archive.search(
            user_id=USER_ID,
            query=FALLBACK_HIT,
            n_results=2,
            thread_id=20,
            scope_chain=[(collection_name(USER_ID, 10), None)],
        )

        assert FALLBACK_HIT not in contents(results)

    async def test_fallback_excludes_already_searched_collections(
        self, archive: InternalChromaLongConversationMemory
    ) -> None:
        """The fallback receives the scope collections in its exclude set."""
        await seed(archive, USER_ID, thread_id=20, messages=[(300, CHILD_NOTE)])
        # An existing but empty parent: the chain yields a single hit.
        await archive._get_or_create_collection(user_id=USER_ID, thread_id=10)

        list_spy = AsyncMock(wraps=archive._list_other_user_collections)
        archive._list_other_user_collections = list_spy  # type: ignore[method-assign]

        # n_results=2 with only one chain hit forces the fallback to run.
        await archive.search(
            user_id=USER_ID,
            query=CHILD_NOTE,
            n_results=2,
            thread_id=20,
            scope_chain=[(collection_name(USER_ID, 10), None)],
        )

        list_spy.assert_awaited_once()
        exclude = list_spy.await_args.kwargs["exclude"]
        assert collection_name(USER_ID, 20) in exclude
        assert collection_name(USER_ID, 10) in exclude

    async def test_fallback_is_skipped_when_lineage_yields_enough_results(
        self, archive: InternalChromaLongConversationMemory
    ) -> None:
        """No fallback search runs when the chain already returned enough hits."""
        await seed(archive, USER_ID, thread_id=20, messages=[(300, CHILD_NOTE)])
        await seed(archive, USER_ID, thread_id=30, messages=[(400, FALLBACK_HIT)])
        await seed(archive, USER_ID, thread_id=10, messages=[(100, PARENT_BEFORE_FORK)])

        list_spy = AsyncMock(wraps=archive._list_other_user_collections)
        archive._list_other_user_collections = list_spy  # type: ignore[method-assign]

        results = await archive.search(
            user_id=USER_ID,
            query=CHILD_NOTE,
            n_results=1,
            thread_id=20,
            scope_chain=[(collection_name(USER_ID, 10), None)],
        )

        assert CHILD_NOTE in contents(results)
        list_spy.assert_not_awaited()

    async def test_fallback_merges_into_ranked_results(self, archive: InternalChromaLongConversationMemory) -> None:
        """Fallback hits obey the same merge, dedup and cap rules."""
        await seed(archive, USER_ID, thread_id=20, messages=[(1, "alpha one document"), (2, "alpha two document")])
        await seed(archive, USER_ID, thread_id=30, messages=[(3, "alpha three document")])

        # The chain (current collection only: the ancestor is missing) yields
        # 2 hits (< 3), the fallback adds exactly one more.
        results = await archive.search(
            user_id=USER_ID,
            query="alpha one document",
            n_results=3,
            thread_id=20,
            scope_chain=[(collection_name(USER_ID, 10), None)],
        )

        assert len(results) == 3
        assert "alpha one document" in contents(results)
        assert "alpha three document" in contents(results)

    async def test_no_fallback_for_a_plain_single_scope_search(
        self, archive: InternalChromaLongConversationMemory
    ) -> None:
        """Without a scope chain the search stays in the current collection."""
        await seed(archive, USER_ID, thread_id=20, messages=[(300, UNRELATED)])
        await seed(archive, USER_ID, thread_id=30, messages=[(400, FALLBACK_HIT)])

        results = await archive.search(
            user_id=USER_ID,
            query=FALLBACK_HIT,
            n_results=1,
            thread_id=20,
        )

        assert FALLBACK_HIT not in contents(results)


class TestSingleScopeBackwardCompatibility:
    """A single scope reproduces the legacy current-collection-only behavior."""

    async def test_single_scope_equals_no_chain(self, archive: InternalChromaLongConversationMemory) -> None:
        """``scope_chain=[(current, None)]`` behaves exactly like no chain."""
        await seed(archive, USER_ID, thread_id=20, messages=[(1, "alpha one document"), (2, "alpha two document")])
        await seed(archive, USER_ID, thread_id=10, messages=[(100, PARENT_BEFORE_FORK)])

        without_chain = await archive.search(user_id=USER_ID, query="alpha one document", n_results=5, thread_id=20)
        with_single_scope = await archive.search(
            user_id=USER_ID,
            query="alpha one document",
            n_results=5,
            thread_id=20,
            scope_chain=[SearchScope(collection=collection_name(USER_ID, 20))],
        )

        assert message_ids(without_chain) == message_ids(with_single_scope)
        # The parent collection exists but was never consulted.
        assert PARENT_BEFORE_FORK not in contents(with_single_scope)


class TestExternalBackendScopeSearch:
    """Wire-level verification of the external backend's scope search."""

    @pytest.fixture
    def external_memory(self) -> Iterator[ExternalChromaLongConversationMemory]:
        """An external memory with a mocked async client, singleton-reset.

        Yields:
            The memory instance under test.
        """
        SingletonMeta._instances.pop(ExternalChromaLongConversationMemory, None)
        memory = ExternalChromaLongConversationMemory(embedding_function=HashEmbeddingFunction())
        memory._client = AsyncMock()
        yield memory
        SingletonMeta._instances.pop(ExternalChromaLongConversationMemory, None)

    @staticmethod
    def query_result(message_id: str, document: str, boundary: int | None, batch_id: str = "") -> dict[str, Any]:
        """Build one raw single-hit query result.

        Args:
            message_id: The message id of the hit.
            document: The document text.
            boundary: Numeric id to store (omitted from metadata when None).
            batch_id: Batch label of the hit.

        Returns:
            A raw ChromaDB query result dictionary.
        """
        metadata: dict[str, Any] = {
            "message_id": message_id,
            "batch_id": batch_id,
            "msg_pos": 0,
            "prev_batch_id": "",
            "thread_id": "10",
            "role": "user",
            "timestamp": "2020-01-01T00:00:00",
        }
        if boundary is not None:
            metadata["message_id_num"] = boundary
        return {
            "ids": [[message_id]],
            "documents": [[document]],
            "metadatas": [[metadata]],
            "distances": [[0.25]],
        }

    async def test_boundary_scope_sends_numeric_where_and_includes_legacy_docs(
        self, external_memory: ExternalChromaLongConversationMemory
    ) -> None:
        """Bounded scopes filter on ``message_id_num`` and merge legacy hits."""
        current_collection = AsyncMock()
        current_collection.query.return_value = self.query_result("300", CHILD_NOTE, 300)
        parent_collection = AsyncMock()
        parent_collection.query.side_effect = [
            self.query_result("legacy-1", LEGACY_DOC, None),  # unfiltered pass
            self.query_result("100", PARENT_BEFORE_FORK, 100),  # bounded pass
        ]

        external_memory._get_or_create_collection = AsyncMock(return_value=current_collection)  # type: ignore[method-assign]
        external_memory._client.get_collection = AsyncMock(return_value=parent_collection)

        results = await external_memory.search(
            user_id=USER_ID,
            query=PARENT_BEFORE_FORK,
            n_results=5,
            thread_id=20,
            scope_chain=[(collection_name(USER_ID, 10), 150)],
        )

        # The ancestor query used the numeric where filter...
        bounded_call = parent_collection.query.call_args_list[1]
        assert bounded_call.kwargs["where"] == {"message_id_num": {"$lte": 150}}
        assert bounded_call.kwargs["n_results"] == 5
        # ...the unfiltered pass ran too (legacy-doc rescue)...
        assert "where" not in parent_collection.query.call_args_list[0].kwargs
        # ...and both the bounded and the legacy hits were merged in.
        assert PARENT_BEFORE_FORK in contents(results)
        assert LEGACY_DOC in contents(results)
        assert CHILD_NOTE in contents(results)

    async def test_unbounded_scope_and_current_collection_query_without_where(
        self, external_memory: ExternalChromaLongConversationMemory
    ) -> None:
        """Scopes without a boundary never send a where filter."""
        current_collection = AsyncMock()
        current_collection.query.return_value = self.query_result("300", CHILD_NOTE, 300)
        parent_collection = AsyncMock()
        parent_collection.query.return_value = self.query_result("100", PARENT_BEFORE_FORK, 100)

        external_memory._get_or_create_collection = AsyncMock(return_value=current_collection)  # type: ignore[method-assign]
        external_memory._client.get_collection = AsyncMock(return_value=parent_collection)

        await external_memory.search(
            user_id=USER_ID,
            query=PARENT_BEFORE_FORK,
            n_results=5,
            thread_id=20,
            scope_chain=[(collection_name(USER_ID, 10), None)],
        )

        assert "where" not in parent_collection.query.call_args.kwargs
        assert "where" not in current_collection.query.call_args.kwargs

    async def test_missing_ancestor_collection_is_skipped(
        self, external_memory: ExternalChromaLongConversationMemory
    ) -> None:
        """A missing ancestor collection neither raises nor aborts the search."""

        async def get_collection(name: str, **kwargs: Any) -> Any:
            if name == collection_name(USER_ID, 999):
                raise NotFoundError(f"Collection {name} does not exist.")
            return AsyncMock()

        current_collection = AsyncMock()
        current_collection.query.return_value = self.query_result("300", CHILD_NOTE, 300)
        external_memory._get_or_create_collection = AsyncMock(return_value=current_collection)  # type: ignore[method-assign]
        external_memory._client.get_collection = get_collection
        # Enough results from the current collection: the fallback must not run.
        external_memory._client.list_collections = AsyncMock(return_value=[])

        results = await external_memory.search(
            user_id=USER_ID,
            query=CHILD_NOTE,
            n_results=1,
            thread_id=20,
            scope_chain=[(collection_name(USER_ID, 999), 100)],
        )

        assert CHILD_NOTE in contents(results)
        external_memory._client.list_collections.assert_not_awaited()

    async def test_global_fallback_searches_only_the_users_other_collections(
        self, external_memory: ExternalChromaLongConversationMemory
    ) -> None:
        """The fallback enumerates user-prefixed collections minus searched ones."""
        current_collection = AsyncMock()
        current_collection.query.return_value = {"ids": [[]], "documents": [[]], "metadatas": [[]], "distances": [[]]}
        fallback_collection = AsyncMock()
        fallback_collection.query.return_value = self.query_result("400", FALLBACK_HIT, 400)

        external_memory._get_or_create_collection = AsyncMock(return_value=current_collection)  # type: ignore[method-assign]

        async def get_collection(name: str, **kwargs: Any) -> Any:
            if name == collection_name(USER_ID, 30):
                return fallback_collection
            raise NotFoundError(f"Collection {name} does not exist.")

        external_memory._client.get_collection = AsyncMock(side_effect=get_collection)
        external_memory._client.list_collections = AsyncMock(
            return_value=[
                SimpleNamespace(name=collection_name(USER_ID, 20)),  # current, already searched
                SimpleNamespace(name=collection_name(USER_ID, 30)),  # eligible
                SimpleNamespace(name=collection_name(USER_ID, 0)),  # unthreaded, eligible
                SimpleNamespace(name="user_999_thread_40"),  # foreign user
                SimpleNamespace(name=f"user_{USER_ID}2_thread_50"),  # prefix collision
            ]
        )

        # A chain whose ancestor is missing: the lineage path yields no hits,
        # so the global fallback must run.
        results = await external_memory.search(
            user_id=USER_ID,
            query=FALLBACK_HIT,
            n_results=1,
            thread_id=20,
            scope_chain=[(collection_name(USER_ID, 10), None)],
        )

        assert FALLBACK_HIT in contents(results)
        queried_names = [call.kwargs["name"] for call in external_memory._client.get_collection.await_args_list]
        assert collection_name(USER_ID, 30) in queried_names
        assert collection_name(USER_ID, 0) in queried_names
        assert "user_999_thread_40" not in queried_names
        assert f"user_{USER_ID}2_thread_50" not in queried_names
        assert collection_name(USER_ID, 20) not in queried_names
