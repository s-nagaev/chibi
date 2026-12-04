"""Prompt-context injection and turn persistence of attachment metadata."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import AsyncMock

import pytest

from chibi.interfaces.stdio_interface import StdioInterface
from chibi.models import AttachmentMeta, Message
from chibi.schemas.app import ChatResponseSchema, UsageSchema
from chibi.services.user import (
    apply_prompt_attachments,
    get_llm_chat_completion_answer,
    reset_turn_media,
    reset_turn_uploads,
    stamp_turn_attachments,
)


def make_upload(path: str) -> AttachmentMeta:
    """Build a validated user-upload metadata object.

    Args:
        path: Storage path of the renamed upload.

    Returns:
        The attachment metadata as produced by the upload validation.
    """
    return AttachmentMeta(path=path, filename="report.pdf", mime_type="application/pdf", size=13, kind="file")


def make_media(path: str) -> AttachmentMeta:
    """Build an agent-produced media metadata object.

    Args:
        path: Storage path of the saved media file.

    Returns:
        The attachment metadata as produced by a media send.
    """
    return AttachmentMeta(path=path, filename="song.mp3", mime_type="audio/mpeg", size=20, kind="audio")


def test_prompt_attachments_injects_structured_block() -> None:
    """Validated uploads surface as a structured attachments block."""
    interface = StdioInterface(42, "hi", {}, lambda text: None)
    interface.uploaded_attachments = [make_upload("/data/uploads/a/b.pdf")]
    prompt: dict = {"user": "hi", "type": "user message"}
    apply_prompt_attachments(prompt=prompt, interface=interface)
    assert prompt["attachments"] == [
        {
            "path": "/data/uploads/a/b.pdf",
            "filename": "report.pdf",
            "mime_type": "application/pdf",
            "size": 13,
            "kind": "file",
        }
    ]


def test_prompt_attachments_noop_without_uploads() -> None:
    """A turn without uploads leaves the prompt untouched."""
    interface = StdioInterface(42, "hi", {}, lambda text: None)
    prompt: dict = {"user": "hi", "type": "user message"}
    apply_prompt_attachments(prompt=prompt, interface=interface)
    assert "attachments" not in prompt


def test_stamp_turn_attachments_puts_uploads_on_user_message() -> None:
    """Uploads are recorded on the turn's user message."""
    interface = StdioInterface(42, "hi", {}, lambda text: None)
    interface.uploaded_attachments = [make_upload("/data/uploads/a/b.pdf")]
    user_message = Message(role="user", content="look")
    assistant_message = Message(role="assistant", content="done")
    stamp_turn_attachments(
        interface=interface,
        new_message_to_llm=user_message,
        new_messages=[assistant_message],
    )
    assert user_message.attachments == [make_upload("/data/uploads/a/b.pdf")]
    assert assistant_message.attachments is None


def test_stamp_turn_attachments_puts_media_on_last_assistant_message() -> None:
    """Agent media is recorded on the last assistant message of the turn."""
    interface = StdioInterface(42, "hi", {}, lambda text: None)
    interface.media_attachments.append(make_media("/data/media/a/c.mp3"))
    tool_message = Message(role="tool", content="{}")
    assistant_message = Message(role="assistant", content="done")
    stamp_turn_attachments(
        interface=interface,
        new_message_to_llm=Message(role="user", content="hi"),
        new_messages=[tool_message, assistant_message],
    )
    assert tool_message.attachments is None
    assert assistant_message.attachments == [make_media("/data/media/a/c.mp3")]


def test_stamp_turn_attachments_does_not_overwrite_existing_uploads() -> None:
    """Stamping is idempotent for the user message."""
    interface = StdioInterface(42, "hi", {}, lambda text: None)
    upload = make_upload("/data/uploads/a/b.pdf")
    interface.uploaded_attachments = [upload]
    user_message = Message(role="user", content="look", attachments=[upload])
    stamp_turn_attachments(
        interface=interface,
        new_message_to_llm=user_message,
        new_messages=[],
    )
    assert user_message.attachments == [upload]


def test_stamp_turn_attachments_noop_for_plain_interface() -> None:
    """Interfaces without attachment support (e.g. Telegram) are untouched."""

    class PlainInterface:
        """Minimal interface carrying no attachment attributes."""

        thread_id = 1

    interface = PlainInterface()
    user_message = Message(role="user", content="hi")
    assistant_message = Message(role="assistant", content="done")
    stamp_turn_attachments(
        interface=interface,  # type: ignore[arg-type]
        new_message_to_llm=user_message,
        new_messages=[assistant_message],
    )
    assert user_message.attachments is None
    assert assistant_message.attachments is None


def test_stamp_turn_attachments_clears_media_between_turns() -> None:
    """Two consecutive turns on one interface stamp only their own media."""
    interface = StdioInterface(42, "hi", {}, lambda text: None)
    video_one = AttachmentMeta(
        path="/data/media/a/v4.mp4", filename="v4.mp4", mime_type="video/mp4", size=100, kind="video"
    )
    video_two = AttachmentMeta(
        path="/data/media/a/v6.mp4", filename="v6.mp4", mime_type="video/mp4", size=200, kind="video"
    )
    interface.media_attachments.append(video_one)
    first_assistant = Message(role="assistant", content="first")
    stamp_turn_attachments(
        interface=interface,
        new_message_to_llm=Message(role="user", content="make a video"),
        new_messages=[first_assistant],
    )
    assert first_assistant.attachments == [video_one]
    assert interface.media_attachments == []
    interface.media_attachments.append(video_two)
    second_assistant = Message(role="assistant", content="second")
    stamp_turn_attachments(
        interface=interface,
        new_message_to_llm=Message(role="user", content="another one"),
        new_messages=[second_assistant],
    )
    assert second_assistant.attachments == [video_two]
    assert interface.media_attachments == []


def test_stamp_turn_attachments_clears_uploads_after_stamping() -> None:
    """Uploads are not re-stamped onto the next turn's user message."""
    interface = StdioInterface(42, "hi", {}, lambda text: None)
    interface.uploaded_attachments = [make_upload("/data/uploads/a/b.pdf")]
    first_user_message = Message(role="user", content="look")
    stamp_turn_attachments(
        interface=interface,
        new_message_to_llm=first_user_message,
        new_messages=[Message(role="assistant", content="done")],
    )
    assert first_user_message.attachments == [make_upload("/data/uploads/a/b.pdf")]
    assert interface.uploaded_attachments is None
    second_user_message = Message(role="user", content="tool response turn")
    stamp_turn_attachments(
        interface=interface,
        new_message_to_llm=second_user_message,
        new_messages=[Message(role="assistant", content="done")],
    )
    assert second_user_message.attachments is None


def test_reset_turn_media_noop_for_plain_interface() -> None:
    """Interfaces without attachment support are reset without errors."""

    class PlainInterface:
        """Minimal interface carrying no attachment attributes."""

        thread_id = 1

    interface = PlainInterface()
    reset_turn_media(interface=cast(Any, interface))
    assert getattr(interface, "media_attachments", None) is None
    reset_turn_uploads(interface=cast(Any, interface))
    assert getattr(interface, "uploaded_attachments", None) is None


def test_reset_turn_media_clears_in_place() -> None:
    """The media list is emptied in place, so holders of the same list see it."""
    interface = StdioInterface(42, "hi", {}, lambda text: None)
    media = interface.media_attachments
    media.append(make_media("/data/media/a/c.mp3"))
    reset_turn_media(interface=interface)
    assert interface.media_attachments == []
    assert media == []


def test_reset_turn_uploads_sets_uploads_to_none() -> None:
    """Consumed uploads are dropped so the next turn cannot re-use them."""
    interface = StdioInterface(42, "hi", {}, lambda text: None)
    interface.uploaded_attachments = [make_upload("/data/uploads/a/b.pdf")]
    reset_turn_uploads(interface=interface)
    assert interface.uploaded_attachments is None


class _TurnInterface:
    """Minimal interface with attachment state for turn-level tests."""

    storage_id = 1
    thread_id = 0
    user_data = "Test user"
    chat_data = "test chat"
    context = object()

    def __init__(self) -> None:
        """Start the interface with empty per-turn attachment state."""
        self.media_attachments: list[AttachmentMeta] = []
        self.uploaded_attachments: list[AttachmentMeta] | None = None


def _turn_db(fake_user: Any) -> AsyncMock:
    """Build a database mock returning the given user and an empty history.

    Args:
        fake_user: The recording user fixture.

    Returns:
        The mocked database.
    """
    db = AsyncMock()
    db.get_or_create_user.return_value = fake_user
    db.get_conversation_messages.return_value = []
    return db


def _turn_user() -> Any:
    """Build a user fixture whose provider returns a single assistant message.

    Returns:
        A stand-in user exposing the provider selection the turn needs.
    """
    provider = AsyncMock()
    assistant_message = Message(role="assistant", content="done")
    provider.get_chat_response.return_value = (
        ChatResponseSchema(answer="ok", provider="test-provider", model="test-model", usage=UsageSchema()),
        [assistant_message],
    )
    return SimpleNamespace(
        stt_provider=None,
        get_active_llm_provider=lambda thread_id: provider,
        get_active_llm_model=lambda thread_id: "test-model",
        provider=provider,
        _turn_assistant_message=assistant_message,
    )


@pytest.mark.asyncio
async def test_user_turn_drops_media_left_by_a_turn_that_never_stamps() -> None:
    """Media recorded by a non-persisting command turn never reaches the next turn.

    Reproduces the ``/imagine`` leak: the command branch appends media to the
    interface and never stamps a message, and the next ordinary prompt turn
    must start with an empty media list.
    """
    interface = _TurnInterface()
    interface.media_attachments.append(make_media("/data/media/a/i.png"))
    fake_user = _turn_user()
    await get_llm_chat_completion_answer.__wrapped__(
        _turn_db(fake_user), 1, cast(Any, interface), user_text_message="hi"
    )
    assert interface.media_attachments == []
    assert fake_user._turn_assistant_message.attachments is None


@pytest.mark.asyncio
async def test_tool_response_turn_stamps_media_pending_from_a_background_tool() -> None:
    """A tool-response turn keeps media a background tool sent while finishing.

    Media-producing tools run in the background: they send their output
    (recording it on the interface) and only then re-enter the turn loop with
    the tool result, so that turn's answer must carry the media.
    """
    interface = _TurnInterface()
    interface.media_attachments.append(make_media("/data/media/a/song.mp3"))
    fake_user = _turn_user()
    tool_message = cast(Any, SimpleNamespace(tool_name="tool", model_dump=lambda: {}))
    await get_llm_chat_completion_answer.__wrapped__(
        _turn_db(fake_user), 1, cast(Any, interface), tool_message=tool_message
    )
    assert interface.media_attachments == []
    assert fake_user._turn_assistant_message.attachments == [make_media("/data/media/a/song.mp3")]
