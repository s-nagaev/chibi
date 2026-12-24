import re
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fakeredis import FakeAsyncRedis

import chibi.config  # noqa: F401
from chibi.exceptions import AttachmentValidationError
from chibi.interfaces.telegram_interface import TelegramInterface
from chibi.interfaces.terminal_interface import TerminalInterface
from chibi.models import AttachmentMeta, Message, User
from chibi.storage import attachments as attachment_storage
from chibi.storage.attachments import (
    MAX_ATTACHMENT_BYTES,
    MAX_ATTACHMENTS_PER_MESSAGE,
    MAX_FILE_ATTACHMENT_BYTES,
    ensure_attachment_dir,
    ensure_attachments_capacity,
    kind_from_mime,
    sanitize_filename,
    validate_upload,
)
from chibi.storage.redis import RedisStorage


@pytest.fixture
def uploads_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Redirect attachment storage into a temporary directory and return its uploads root."""
    monkeypatch.setattr(attachment_storage.application_settings, "local_data_path", str(tmp_path))
    return tmp_path / "uploads"


def make_meta(path: str) -> AttachmentMeta:
    """Build a minimal attachment metadata object for persistence tests."""
    return AttachmentMeta(
        path=path,
        filename="photo.png",
        mime_type="image/png",
        size=1234,
        kind="image",
    )


async def test_message_attachments_survive_redis_roundtrip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Attachments serialized on a Message persist through the Redis storage and validate back."""
    fake = FakeAsyncRedis()

    async def fake_create(cls, url: str, password=None, db=0) -> RedisStorage:
        instance = cls(url, password, db)
        instance.redis = fake
        return instance

    monkeypatch.setattr(RedisStorage, "create", classmethod(fake_create), raising=True)
    storage = await RedisStorage.create("redis://localhost", None, 0)
    try:
        await storage.redis.flushdb()
        user = User(id=1)
        message = Message(role="user", content="see attachment", attachments=[make_meta("/data/uploads/a/b.png")])
        await storage.add_message(user=user, message=message, thread_id=7)

        raw = await fake.get("user:1:thread:7:message:%d" % message.id)
        assert raw is not None
        restored = Message.model_validate_json(raw)
        assert restored.attachments is not None
        assert restored.attachments == message.attachments
    finally:
        await storage.close()


def test_message_attachments_stripped_from_openai_payload() -> None:
    """to_openai must never leak attachment metadata into the provider payload."""
    message = Message(role="user", content="hello", attachments=[make_meta("/data/uploads/a/b.png")])
    payload = message.to_openai()
    assert "attachments" not in payload
    assert payload["content"] == "hello"


def test_message_attachments_stripped_from_anthropic_payload() -> None:
    """to_anthropic builds its payload explicitly, so attachments must be absent."""
    message = Message(role="user", content="hello", attachments=[make_meta("/data/uploads/a/b.png")])
    payload = message.to_anthropic()
    assert "attachments" not in payload


def test_attachment_caps_are_declared_as_named_constants() -> None:
    """The per-message cap and per-kind size caps are the binding named constants."""
    assert MAX_ATTACHMENTS_PER_MESSAGE == 20
    assert MAX_ATTACHMENT_BYTES["image"] == 20 * 1024 * 1024
    assert MAX_ATTACHMENT_BYTES["audio"] == 25 * 1024 * 1024
    assert MAX_ATTACHMENT_BYTES["video"] == 200 * 1024 * 1024
    assert MAX_ATTACHMENT_BYTES["file"] == MAX_FILE_ATTACHMENT_BYTES == 50 * 1024 * 1024


def test_ensure_attachment_dir_lazy_mkdir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Directory convention <root>/{media,uploads}/<storage_id>/<thread_id>/ is created lazily."""
    monkeypatch.setattr(attachment_storage.application_settings, "local_data_path", str(tmp_path))
    media_dir = ensure_attachment_dir("media", "ide", 42)
    uploads_dir = ensure_attachment_dir("uploads", "ide", 42)
    assert media_dir == tmp_path / "media" / "ide" / "42"
    assert uploads_dir == tmp_path / "uploads" / "ide" / "42"
    assert media_dir.is_dir()
    assert uploads_dir.is_dir()


def test_attachment_dir_rejects_traversal_storage_id(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A storage id containing path separators or traversal is rejected."""
    monkeypatch.setattr(attachment_storage.application_settings, "local_data_path", str(tmp_path))
    with pytest.raises(AttachmentValidationError):
        attachment_storage.attachment_dir("uploads", "../evil", 1)
    with pytest.raises(AttachmentValidationError):
        attachment_storage.attachment_dir("uploads", "a/b", 1)


def test_validate_upload_renames_to_backend_uuid(uploads_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A valid upload is renamed to a uuid name; the original filename stays metadata only."""
    thread_dir = uploads_dir / "ide" / "7"
    thread_dir.mkdir(parents=True)
    original = thread_dir / "holiday photo.png"
    original.write_bytes(b"pngbytes")

    meta = validate_upload(
        path=original,
        storage_id="ide",
        thread_id=7,
        filename="holiday photo.png",
        mime_type="image/png",
    )

    assert meta.path != str(original)
    stored = Path(meta.path)
    assert stored.parent == thread_dir
    assert stored.is_file()
    assert stored.read_bytes() == b"pngbytes"
    assert re.fullmatch(r"[0-9a-f]{32}\.png", stored.name)
    assert not original.exists()
    assert meta.filename == "holiday photo.png"
    assert meta.mime_type == "image/png"
    assert meta.kind == "image"
    assert meta.size == len(b"pngbytes")


def test_validate_upload_rejects_path_outside_uploads_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A client path outside the uploads root is rejected before anything is moved."""
    monkeypatch.setattr(attachment_storage.application_settings, "local_data_path", str(tmp_path))
    outside = tmp_path / "evil.txt"
    outside.write_text("boom")
    with pytest.raises(AttachmentValidationError):
        validate_upload(path=outside, storage_id="ide", thread_id=7)


def test_validate_upload_rejects_symlinked_file(uploads_dir: Path) -> None:
    """A symlinked upload file is rejected."""
    thread_dir = uploads_dir / "ide" / "7"
    thread_dir.mkdir(parents=True)
    target = uploads_dir / "secret.png"
    target.write_bytes(b"x")
    link = thread_dir / "photo.png"
    link.symlink_to(target)
    with pytest.raises(AttachmentValidationError):
        validate_upload(path=link, storage_id="ide", thread_id=7)


def test_validate_upload_rejects_symlinked_directory(uploads_dir: Path) -> None:
    """A symlinked directory inside the uploads root is rejected."""
    real_dir = uploads_dir / "ide" / "999"
    real_dir.mkdir(parents=True)
    (real_dir / "doc.pdf").write_bytes(b"%PDF")
    thread_dir = uploads_dir / "ide" / "7"
    thread_dir.mkdir(parents=True)
    link_dir = thread_dir / "999"
    link_dir.symlink_to(real_dir)
    with pytest.raises(AttachmentValidationError):
        validate_upload(path=link_dir / "doc.pdf", storage_id="ide", thread_id=7)


def test_validate_upload_enforces_per_kind_size_cap(uploads_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A file larger than the kind cap is rejected and left in place."""
    monkeypatch.setitem(MAX_ATTACHMENT_BYTES, "image", 8)
    thread_dir = uploads_dir / "ide" / "7"
    thread_dir.mkdir(parents=True)
    image = thread_dir / "big.png"
    image.write_bytes(b"0123456789")
    with pytest.raises(AttachmentValidationError):
        validate_upload(path=image, storage_id="ide", thread_id=7, mime_type="image/png")
    assert image.exists()


def test_validate_upload_rejects_inconsistent_mime(uploads_dir: Path) -> None:
    """A mime type that does not belong to the claimed kind is rejected."""
    thread_dir = uploads_dir / "ide" / "7"
    thread_dir.mkdir(parents=True)
    payload = thread_dir / "notes.txt"
    payload.write_bytes(b"text")
    with pytest.raises(AttachmentValidationError):
        validate_upload(path=payload, storage_id="ide", thread_id=7, mime_type="text/plain", kind="image")


def test_validate_upload_non_web_image_attaches_as_file(uploads_dir: Path) -> None:
    """Image types outside the web allowlist degrade to plain file attachments."""
    thread_dir = uploads_dir / "ide" / "7"
    thread_dir.mkdir(parents=True)
    image = thread_dir / "scan.heic"
    image.write_bytes(b"heic")
    meta = validate_upload(path=image, storage_id="ide", thread_id=7)
    assert meta.kind == "file"
    assert meta.size == 4


def test_validate_upload_missing_file(uploads_dir: Path) -> None:
    """A path that does not point at an existing file is rejected."""
    with pytest.raises(AttachmentValidationError):
        validate_upload(path=uploads_dir / "ide" / "7" / "ghost.png", storage_id="ide", thread_id=7)


def test_sanitize_filename_strips_traversal_and_control_characters() -> None:
    """Sanitization removes separators, traversal and control characters."""
    assert sanitize_filename("../../etc/passwd") == "etcpasswd"
    assert sanitize_filename("a/b\\c.txt") == "abc.txt"
    assert sanitize_filename("..\x00.png") == "png"
    assert sanitize_filename("   ") == "file"
    assert len(sanitize_filename("x" * 500)) == 255


def test_ensure_attachments_capacity_enforces_named_constant() -> None:
    """At most MAX_ATTACHMENTS_PER_MESSAGE attachments fit into a single message."""
    metas = [make_meta(f"/data/uploads/a/{i}.png") for i in range(MAX_ATTACHMENTS_PER_MESSAGE)]
    ensure_attachments_capacity(metas[:-1])
    ensure_attachments_capacity(metas, adding=0)
    with pytest.raises(AttachmentValidationError):
        ensure_attachments_capacity(metas)
    with pytest.raises(AttachmentValidationError):
        ensure_attachments_capacity(None, adding=MAX_ATTACHMENTS_PER_MESSAGE + 1)


def test_kind_from_mime_classification() -> None:
    """Known media mimes map to their kinds; everything else is a plain file."""
    assert kind_from_mime("image/png") == "image"
    assert kind_from_mime("audio/mpeg; charset=utf-8") == "audio"
    assert kind_from_mime("Video/MP4") == "video"
    assert kind_from_mime("image/heic") == "file"
    assert kind_from_mime("application/octet-stream") == "file"


async def test_terminal_send_images_returns_empty_list() -> None:
    """The terminal transport only prints, so it reports no persisted media."""
    interface = TerminalInterface(user_id=1)

    assert await interface.send_images(["https://example.com/cat.png"]) == []


async def test_telegram_interface_send_images_returns_empty_list() -> None:
    """Telegram uploads the images and keeps no local file, so the result is empty."""
    update = SimpleNamespace(
        update_id=1,
        effective_chat=SimpleNamespace(id=1, type="private"),
        effective_user=SimpleNamespace(id=1, username="tester", name="Tester"),
        effective_message=None,
    )
    interface = TelegramInterface(cast(Any, update), MagicMock())
    with patch("chibi.interfaces.telegram_interface.send_images", AsyncMock()) as send:
        assert await interface.send_images(["https://example.com/cat.png"]) == []

    send.assert_awaited_once()
