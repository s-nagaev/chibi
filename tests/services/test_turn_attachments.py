"""Prompt-context injection and turn persistence of attachment metadata."""

from __future__ import annotations

from chibi.interfaces.stdio_interface import StdioInterface
from chibi.models import AttachmentMeta, Message
from chibi.services.user import apply_prompt_attachments, stamp_turn_attachments


def make_upload(path: str) -> AttachmentMeta:
    """Build a validated user-upload metadata object.

    Args:
        path: Storage path of the renamed upload.

    Returns:
        The attachment metadata as produced by the upload validation.
    """
    return AttachmentMeta(
        path=path, filename="report.pdf", mime_type="application/pdf", size=13, kind="file"
    )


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
