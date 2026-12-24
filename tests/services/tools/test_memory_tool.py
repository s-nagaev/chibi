"""Tests for SearchInConversationHistoryTool.

The tool resolves the calling thread from the session context, turns that
thread's fork lineage into a chain of search scopes (each ancestor collection
plus the fork boundary of the descendant that forked from it) and hands the
chain to ``memory.search``. A thread without lineage yields an empty chain, so
its search stays exactly the single-collection search it always was.

The first class covers the tool contract, the second the scope-chain assembly
against a real local backend, and the third drives the whole path end to end
over a real embedded ChromaDB: a forked thread reaching its parent's memory up
to the fork point.
"""

import hashlib
from collections.abc import Iterator
from pathlib import Path
from types import MethodType, SimpleNamespace
from typing import Any, cast
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from chromadb import EmbeddingFunction
from chromadb.api.types import Documents, Embeddings

from chibi.config import application_settings
from chibi.memory.abstract import LongConversationMemory, SearchScope
from chibi.memory.chroma import InternalChromaLongConversationMemory
from chibi.models import Message
from chibi.services.providers.tools.exceptions import ToolException
from chibi.services.providers.tools.memory import SearchInConversationHistoryTool
from chibi.services.user import set_thread_lineage
from chibi.storage.local import LocalStorage
from chibi.utils.app import SingletonMeta

USER_ID = 501
PARENT_THREAD_ID = 10
MIDDLE_THREAD_ID = 20
FORKED_THREAD_ID = 30
PRE_FORK_MESSAGE_ID = 100
POST_FORK_MESSAGE_ID = 200
FORK_BOUNDARY = 150
EMBEDDING_DIMENSION = 16
PARENT_BEFORE_FORK = "parent bicycle maintenance tips"
PARENT_AFTER_FORK = "parent zeppelin post-fork secret"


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
        return "test-memory-tool-content-hash"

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


def _session_interface(thread_id: int, storage_id: int = USER_ID) -> MagicMock:
    """Build an interface double carrying only the session identity.

    Args:
        thread_id: Thread the tool invocation runs in.
        storage_id: Storage key of the session.

    Returns:
        The interface double.
    """
    interface = MagicMock()
    interface.storage_id = storage_id
    interface.thread_id = thread_id
    return interface


def _recorded_scope_chain(memory_stub: MagicMock) -> list[SearchScope]:
    """Extract the scope chain the tool handed to the memory search.

    Args:
        memory_stub: The memory double whose call is inspected.

    Returns:
        The ``scope_chain`` keyword argument of the recorded search call.
    """
    assert memory_stub.search.await_args is not None
    return cast(list[SearchScope], memory_stub.search.await_args.kwargs["scope_chain"])


@pytest.fixture
def local_db(tmp_path: Path) -> LocalStorage:
    """Local storage backend pointed at a temp directory.

    Args:
        tmp_path: Per-test temporary directory.

    Returns:
        The storage backend.
    """
    return LocalStorage(storage_path=str(tmp_path))


@pytest.fixture
def patched_db(local_db: LocalStorage) -> Iterator[LocalStorage]:
    """Route every ``@inject_database`` call to the temp LocalStorage.

    Args:
        local_db: The temp storage every injected helper must resolve.

    Yields:
        The temp storage backend.
    """
    fake_provider = SimpleNamespace(get_database=AsyncMock(return_value=local_db))
    with patch("chibi.storage.database._db_provider", fake_provider):
        yield local_db


@pytest.fixture
def embedded_memory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[InternalChromaLongConversationMemory]:
    """Yield a real embedded archive with a fresh client per test.

    Args:
        tmp_path: Per-test temporary directory.
        monkeypatch: Fixture restoring the patched settings afterwards.

    Yields:
        The archive instance under test.
    """
    monkeypatch.setattr(application_settings, "local_data_path", str(tmp_path / "chroma"))
    SingletonMeta._instances.pop(InternalChromaLongConversationMemory, None)
    yield InternalChromaLongConversationMemory(embedding_function=HashEmbeddingFunction())
    SingletonMeta._instances.pop(InternalChromaLongConversationMemory, None)


class TestSearchInConversationHistoryTool:
    """Tests for SearchInConversationHistoryTool."""

    @pytest.fixture
    def mock_memory(self):
        mock = MagicMock()
        mock.search = AsyncMock(
            return_value=[
                {"content": "Test result 1", "metadata": {"role": "user"}},
                {"content": "Test result 2", "metadata": {"role": "assistant"}},
            ]
        )
        return mock

    @pytest.fixture
    def mock_interface(self):
        mock = MagicMock()
        mock.thread_id = 0
        return mock

    @pytest.mark.asyncio
    @pytest.mark.usefixtures("patched_db")
    async def test_function_returns_results(self, mock_memory, mock_interface):
        """Test that search returns results."""
        with patch("chibi.services.providers.tools.memory.memory", mock_memory):
            result = await SearchInConversationHistoryTool.function(
                query="test query",
                limit=5,
                user_id=123,
                interface=mock_interface,
            )

            assert "results" in result
            assert len(result["results"]) == 2
            assert result["count"] == 2
            mock_memory.search.assert_called_once_with(
                user_id=123, query="test query", n_results=5, thread_id=0, scope_chain=[]
            )

    @pytest.mark.asyncio
    @pytest.mark.usefixtures("patched_db")
    async def test_function_uses_default_limit(self, mock_memory, mock_interface):
        """Test that default limit is used when not specified."""
        with patch("chibi.services.providers.tools.memory.memory", mock_memory):
            from chibi.config import application_settings

            await SearchInConversationHistoryTool.function(
                query="test",
                user_id=123,
                interface=mock_interface,
            )

            mock_memory.search.assert_called_once_with(
                user_id=123,
                query="test",
                n_results=application_settings.memory_search_limit,
                thread_id=0,
                scope_chain=[],
            )

    @pytest.mark.asyncio
    async def test_function_raises_when_no_memory(self):
        """Test that ToolException is raised when memory is not configured."""
        with patch("chibi.services.providers.tools.memory.memory", None):
            with pytest.raises(ToolException) as exc_info:
                await SearchInConversationHistoryTool.function(
                    query="test",
                    user_id=123,
                    interface=MagicMock(),
                )

            assert "not configured" in str(exc_info.value)

    @pytest.mark.asyncio
    async def test_function_raises_when_no_user_id(self, mock_memory):
        """Test that ValueError is raised when user_id is missing."""
        with patch("chibi.services.providers.tools.memory.memory", mock_memory):
            with pytest.raises(ValueError) as exc_info:
                await SearchInConversationHistoryTool.function(
                    query="test"
                    # user_id not provided
                )

            assert "user_id" in str(exc_info.value)

    @pytest.mark.asyncio
    @pytest.mark.usefixtures("patched_db")
    async def test_function_returns_empty_when_no_results(self, mock_interface):
        """Test that empty results are handled correctly."""
        mock_mem = MagicMock()
        mock_mem.search = AsyncMock(return_value=[])

        with patch("chibi.services.providers.tools.memory.memory", mock_mem):
            result = await SearchInConversationHistoryTool.function(
                query="nonexistent", user_id=123, interface=mock_interface
            )

            assert "No matching conversations found" in result["message"]

    def test_tool_definition(self):
        """Test that tool definition is correct."""
        with patch("chibi.services.providers.tools.memory.memory", None):
            assert SearchInConversationHistoryTool.name == "search_in_conversation_history"

            # Check definition structure
            definition = SearchInConversationHistoryTool.definition
            assert definition["type"] == "function"
            assert "function" in definition
            assert definition["function"]["name"] == "search_in_conversation_history"

            # Check parameters
            params = definition["function"]["parameters"]
            assert params["type"] == "object"
            assert isinstance(params["properties"], dict)
            assert "query" in params["properties"]
            assert "limit" in params["properties"]
            assert params["required"] == ["query"]

    def test_tool_description_mentions_the_lineage(self):
        """The model must know that the search follows the thread's lineage."""
        description = str(SearchInConversationHistoryTool.definition["function"]["description"])

        assert "lineage" in description
        assert "forked" in description


class TestSearchScopeChain:
    """The tool assembles ancestor scopes from the calling thread's lineage."""

    @pytest.fixture
    def recording_memory(self) -> MagicMock:
        """Memory double that records the search call and keeps the real naming rule."""
        stub = MagicMock()
        stub.search = AsyncMock(return_value=[])
        stub._get_collection_name = MethodType(LongConversationMemory._get_collection_name, stub)
        return stub

    @pytest.mark.asyncio
    @pytest.mark.usefixtures("patched_db")
    async def test_thread_without_lineage_searches_its_own_collection_only(self, recording_memory: MagicMock) -> None:
        """A thread that was never forked keeps the plain single-collection search."""
        with patch("chibi.services.providers.tools.memory.memory", recording_memory):
            await SearchInConversationHistoryTool.function(
                query="bicycles", user_id=USER_ID, interface=_session_interface(42)
            )

        assert _recorded_scope_chain(recording_memory) == []
        assert recording_memory.search.await_args.kwargs["thread_id"] == 42

    @pytest.mark.asyncio
    @pytest.mark.usefixtures("patched_db")
    async def test_single_fork_yields_the_parent_collection_at_its_boundary(self, recording_memory: MagicMock) -> None:
        """One lineage record becomes one scope: parent collection plus boundary."""
        await set_thread_lineage(
            storage_id=USER_ID,
            thread_id=FORKED_THREAD_ID,
            parent_thread_id=PARENT_THREAD_ID,
            boundary_message_id=FORK_BOUNDARY,
        )

        with patch("chibi.services.providers.tools.memory.memory", recording_memory):
            await SearchInConversationHistoryTool.function(
                query="bicycles", user_id=USER_ID, interface=_session_interface(FORKED_THREAD_ID)
            )

        assert _recorded_scope_chain(recording_memory) == [
            SearchScope(collection="user_501_thread_10", boundary=FORK_BOUNDARY)
        ]

    @pytest.mark.asyncio
    @pytest.mark.usefixtures("patched_db")
    async def test_multi_level_lineage_orders_ancestors_nearest_first(self, recording_memory: MagicMock) -> None:
        """Every ancestor is walked, with its own descendant's boundary attached."""
        await set_thread_lineage(
            storage_id=USER_ID,
            thread_id=FORKED_THREAD_ID,
            parent_thread_id=MIDDLE_THREAD_ID,
            boundary_message_id=20_001,
        )
        await set_thread_lineage(
            storage_id=USER_ID,
            thread_id=MIDDLE_THREAD_ID,
            parent_thread_id=PARENT_THREAD_ID,
            boundary_message_id=10_042,
        )
        await set_thread_lineage(
            storage_id=USER_ID, thread_id=PARENT_THREAD_ID, parent_thread_id=0, boundary_message_id=7
        )

        with patch("chibi.services.providers.tools.memory.memory", recording_memory):
            await SearchInConversationHistoryTool.function(
                query="bicycles", user_id=USER_ID, interface=_session_interface(FORKED_THREAD_ID)
            )

        assert _recorded_scope_chain(recording_memory) == [
            SearchScope(collection="user_501_thread_20", boundary=20_001),
            SearchScope(collection="user_501_thread_10", boundary=10_042),
            SearchScope(collection="user_501", boundary=7),
        ]

    @pytest.mark.asyncio
    @pytest.mark.usefixtures("patched_db")
    async def test_lineage_cycle_is_walked_once(self, recording_memory: MagicMock) -> None:
        """A cycle in the lineage records terminates instead of looping forever."""
        await set_thread_lineage(
            storage_id=USER_ID, thread_id=FORKED_THREAD_ID, parent_thread_id=MIDDLE_THREAD_ID, boundary_message_id=5
        )
        await set_thread_lineage(
            storage_id=USER_ID, thread_id=MIDDLE_THREAD_ID, parent_thread_id=FORKED_THREAD_ID, boundary_message_id=6
        )

        with patch("chibi.services.providers.tools.memory.memory", recording_memory):
            await SearchInConversationHistoryTool.function(
                query="bicycles", user_id=USER_ID, interface=_session_interface(FORKED_THREAD_ID)
            )

        assert _recorded_scope_chain(recording_memory) == [SearchScope(collection="user_501_thread_20", boundary=5)]

    @pytest.mark.asyncio
    @pytest.mark.usefixtures("patched_db")
    async def test_subagent_caller_thread_drives_the_chain(self, recording_memory: MagicMock) -> None:
        """Without an interface the injected caller thread still resolves the chain."""
        await set_thread_lineage(
            storage_id=USER_ID,
            thread_id=FORKED_THREAD_ID,
            parent_thread_id=PARENT_THREAD_ID,
            boundary_message_id=FORK_BOUNDARY,
        )

        with patch("chibi.services.providers.tools.memory.memory", recording_memory):
            await SearchInConversationHistoryTool.function(
                query="bicycles",
                user_id=USER_ID,
                caller_storage_id=USER_ID,
                caller_thread_id=FORKED_THREAD_ID,
                interface=None,
            )

        assert _recorded_scope_chain(recording_memory) == [
            SearchScope(collection="user_501_thread_10", boundary=FORK_BOUNDARY)
        ]
        assert recording_memory.search.await_args.kwargs["thread_id"] == FORKED_THREAD_ID


class TestSearchToolForkIntegration:
    """End-to-end over a real archive: a fork reaches its parent's pre-fork memory."""

    @pytest.mark.asyncio
    @pytest.mark.usefixtures("patched_db")
    async def test_forked_thread_sees_parent_memory_up_to_the_fork_point(
        self, embedded_memory: InternalChromaLongConversationMemory
    ) -> None:
        """The chain assembled by the tool filters the parent's post-fork messages out."""
        await embedded_memory.archive(
            user_id=USER_ID,
            messages=[Message(id=PRE_FORK_MESSAGE_ID, role="user", content=PARENT_BEFORE_FORK)],
            thread_id=PARENT_THREAD_ID,
        )
        await embedded_memory.archive(
            user_id=USER_ID,
            messages=[Message(id=POST_FORK_MESSAGE_ID, role="user", content=PARENT_AFTER_FORK)],
            thread_id=PARENT_THREAD_ID,
        )
        await set_thread_lineage(
            storage_id=USER_ID,
            thread_id=FORKED_THREAD_ID,
            parent_thread_id=PARENT_THREAD_ID,
            boundary_message_id=FORK_BOUNDARY,
        )

        with patch("chibi.services.providers.tools.memory.memory", embedded_memory):
            result = await SearchInConversationHistoryTool.function(
                query=PARENT_BEFORE_FORK, limit=5, user_id=USER_ID, interface=_session_interface(FORKED_THREAD_ID)
            )

        contents = {item.content for item in result["results"]}
        assert PARENT_BEFORE_FORK in contents
        assert PARENT_AFTER_FORK not in contents
