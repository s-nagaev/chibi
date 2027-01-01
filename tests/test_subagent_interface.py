"""Tests for the detached SubagentInterface: identity-only, no delivery channel."""

from pathlib import Path

import pytest

from chibi.config import application_settings
from chibi.interfaces.subagent_interface import SubagentInterface


@pytest.fixture()
def interface() -> SubagentInterface:
    """Return a detached interface bound to a fixed parent identity."""
    return SubagentInterface(user_id=1, storage_id=99, thread_id=42)


@pytest.fixture()
def media_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Point the attachment storage root at a temporary directory."""
    monkeypatch.setattr(application_settings, "local_data_path", str(tmp_path))
    return tmp_path


def test_identity_properties(interface: SubagentInterface) -> None:
    """Identity travels from the parent session; chat_id falls back to storage."""
    assert interface.user_id == 1
    assert interface.storage_id == 99
    assert interface.thread_id == 42
    assert interface.chat_id == 99
    assert interface.delivers_to_user is False
    assert interface.uses_uploaded_file_storage is False
    assert "subagent" in interface.user_data


def test_subagent_id_is_optional_and_kept() -> None:
    """The subagent instance id defaults to None and is kept when supplied."""
    assert SubagentInterface(user_id=1, storage_id=99, thread_id=42).subagent_id is None
    assert SubagentInterface(user_id=1, storage_id=99, thread_id=42, subagent_id="abc123").subagent_id == "abc123"


def test_incoming_message_properties_are_absent(interface: SubagentInterface) -> None:
    """A sub-agent request has no incoming message context."""
    assert interface.attached_document is None
    assert interface.attached_document_caption is None


@pytest.mark.parametrize(
    "coro_factory",
    [
        lambda iface: iface.send_message(message="hi"),
        lambda iface: iface.send_audio(audio=b"x"),
        lambda iface: iface.send_video(video=b"x"),
        lambda iface: iface.send_images(images=[b"x"]),
        lambda iface: iface.send_document(document=b"x"),
        lambda iface: iface.create_thread(name="t"),
        lambda iface: iface.rename_thread(new_name="t"),
        lambda iface: iface.delete_thread(),
    ],
)
async def test_delivery_methods_raise(coro_factory, interface: SubagentInterface) -> None:
    """Every user-facing delivery method is structurally closed."""
    with pytest.raises(NotImplementedError):
        await coro_factory(interface)


@pytest.mark.asyncio
async def test_save_media_persists_and_records_metadata(interface: SubagentInterface, media_root: Path) -> None:
    """save_media writes under the parent's media directory and records metadata."""
    meta = await interface.save_media(data=b"image-bytes", filename="cat.png", mime_type="image/png", kind="image")

    stored = Path(meta.path)
    assert stored.exists()
    assert stored.read_bytes() == b"image-bytes"
    expected_dir = media_root / "media" / "99" / "42"
    assert stored.parent == expected_dir
    assert meta.filename == "cat.png"
    assert meta.mime_type == "image/png"
    assert meta.kind == "image"
    assert interface.media_attachments == [meta]


@pytest.mark.asyncio
async def test_save_media_accumulates_attachments(interface: SubagentInterface, media_root: Path) -> None:
    """Multiple saved items are all reported back to the parent."""
    await interface.save_media(data=b"a", filename="a.png", kind="image")
    await interface.save_media(data=b"b", filename="b.mp3", mime_type="audio/mpeg", kind="audio")

    assert len(interface.media_attachments) == 2
    kinds = [meta.kind for meta in interface.media_attachments]
    assert kinds == ["image", "audio"]
