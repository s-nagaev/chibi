"""Tests for the numeric ``message_id_num`` metadata field written at archival.

Both Chroma backends must persist ``message_id_num`` (an ``int`` derived from
``msg.id``) alongside the string ``message_id``. The numeric field exists so a
fork boundary can later be filtered with ``message_id_num <= boundary``.
"""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from chibi.memory.chroma import (
    ExternalChromaLongConversationMemory,
    InternalChromaLongConversationMemory,
)
from chibi.models import Message


@pytest.fixture(scope="function")
def internal_memory() -> InternalChromaLongConversationMemory:
    """InternalChromaLongConversationMemory without a real PersistentClient."""
    with patch("chromadb.PersistentClient"):
        memory = InternalChromaLongConversationMemory(embedding_function=MagicMock())
    return memory


@pytest.fixture(scope="function")
def external_memory() -> ExternalChromaLongConversationMemory:
    """ExternalChromaLongConversationMemory with a mocked async client."""
    memory = ExternalChromaLongConversationMemory(embedding_function=MagicMock())
    memory._client = MagicMock()
    return memory


@pytest.fixture(scope="function")
def message() -> Message:
    """A plain user message with the default integer id."""
    return Message(role="user", content="hello archive")


async def _captured_metadata(memory, message: Message) -> dict:
    """Archive one message against a mocked collection and return its metadata."""
    collection = MagicMock()
    if isinstance(memory, ExternalChromaLongConversationMemory):
        collection.add = AsyncMock()
    memory._get_or_create_collection = AsyncMock(return_value=collection)
    await memory._archive_message(msg=message, batch_id="b1", msg_pos=0, prev_batch_id=None, user_id=1, thread_id=2)
    collection.add.assert_called_once()
    kwargs = collection.add.call_args.kwargs
    assert kwargs["ids"] == [str(message.id)]
    return kwargs["metadatas"][0]


class TestInternalBackendMessageIdNum:
    @pytest.mark.asyncio
    async def test_metadata_contains_numeric_field(
        self, internal_memory: InternalChromaLongConversationMemory, message: Message
    ) -> None:
        metadata = await _captured_metadata(internal_memory, message)
        assert metadata["message_id_num"] == message.id

    @pytest.mark.asyncio
    async def test_numeric_field_is_int(
        self, internal_memory: InternalChromaLongConversationMemory, message: Message
    ) -> None:
        metadata = await _captured_metadata(internal_memory, message)
        assert isinstance(metadata["message_id_num"], int)
        assert not isinstance(metadata["message_id_num"], bool)

    @pytest.mark.asyncio
    async def test_string_field_is_unchanged(
        self, internal_memory: InternalChromaLongConversationMemory, message: Message
    ) -> None:
        metadata = await _captured_metadata(internal_memory, message)
        assert metadata["message_id"] == str(message.id)


class TestExternalBackendMessageIdNum:
    @pytest.mark.asyncio
    async def test_metadata_contains_numeric_field(
        self, external_memory: ExternalChromaLongConversationMemory, message: Message
    ) -> None:
        metadata = await _captured_metadata(external_memory, message)
        assert metadata["message_id_num"] == message.id

    @pytest.mark.asyncio
    async def test_numeric_field_is_int(
        self, external_memory: ExternalChromaLongConversationMemory, message: Message
    ) -> None:
        metadata = await _captured_metadata(external_memory, message)
        assert isinstance(metadata["message_id_num"], int)
        assert not isinstance(metadata["message_id_num"], bool)

    @pytest.mark.asyncio
    async def test_string_field_is_unchanged(
        self, external_memory: ExternalChromaLongConversationMemory, message: Message
    ) -> None:
        metadata = await _captured_metadata(external_memory, message)
        assert metadata["message_id"] == str(message.id)
