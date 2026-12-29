"""Attachment protocol coverage for the IDE stdio transport.

Covers the ``media`` capability handshake, live ``attachment`` frame
emission (interactive turns), the nullable-request-id scheduler path, the
``get_attachments`` command with its Redis round-trip, request upload
validation and the legacy fallback of ``send_images``.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from io import BytesIO
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
from fakeredis import FakeAsyncRedis

import chibi.config  # noqa: F401
import chibi.interfaces.stdio_runner as stdio_runner_module
from chibi.constants import IDE_STORAGE_ID
from chibi.interfaces.scheduler_interface import (
    StdioSchedulerInterface,
    clear_stdio_attachment_emitter,
    set_stdio_attachment_emitter,
)
from chibi.interfaces.stdio_interface import StdioInterface
from chibi.interfaces.stdio_runner import COMMANDS, PROTOCOL_VERSION, StdioRunner
from chibi.models import AttachmentMeta, Message, User
from chibi.storage import attachments as attachment_storage
from chibi.storage.redis import RedisStorage

READY_FRAME: dict[str, Any] = {
    "type": "ready",
    "protocol_version": PROTOCOL_VERSION,
    "server": {"name": "chibi", "version": "1.0.0"},
    "capabilities": {"commands": COMMANDS, "models": True, "media": True},
}

MEDIA_CAPABILITIES = {"background_messages": True, "media": True}


@pytest.fixture(autouse=True)
def _clean_stdio_attachment_emitter() -> Iterator[None]:
    """Reset the module-level stdio attachment emitter after each test.

    Media-capable runner initialization registers a global scheduler
    attachment emitter; leaving it set leaks into other test modules.
    """
    yield
    clear_stdio_attachment_emitter()


class OutputRecorder:
    """Capture protocol frames written through the locked line writer."""

    def __init__(self) -> None:
        """Initialize empty captured output."""
        self.frames: list[dict[str, Any]] = []

    async def __call__(self, message: dict[str, Any]) -> None:
        """Capture one protocol frame.

        Args:
            message: JSON-compatible protocol frame.
        """
        self.frames.append(message)


def runner() -> tuple[StdioRunner, list[dict[str, Any]]]:
    """Create a runner with captured protocol output.

    Returns:
        The runner and its mutable captured-frame list.
    """
    instance = StdioRunner()
    recorder = OutputRecorder()
    instance.__dict__["_write_line"] = recorder
    return instance, recorder.frames


def initialize(capabilities: dict[str, Any] | None = None) -> dict[str, Any]:
    """Build an initialize message.

    Args:
        capabilities: Optional client capabilities payload.

    Returns:
        A protocol initialize message.
    """
    message: dict[str, Any] = {"type": "initialize", "protocol_version": PROTOCOL_VERSION}
    if capabilities is not None:
        message["capabilities"] = capabilities
    return message


async def run_request(instance: StdioRunner, request_id: str, thread_id: int, **extra: Any) -> None:
    """Send one protocol request through the runner.

    Args:
        instance: Runner under test.
        request_id: Request identifier.
        thread_id: Thread identifier.
        **extra: Additional request fields (e.g. ``attachments``).
    """
    await instance._handle_message(
        {
            "type": "request",
            "request_id": request_id,
            "thread_id": thread_id,
            "prompt": "hi",
            "workspace_root": "/tmp",
            "active_file": None,
            "selection": None,
            "cursor_position": None,
            "language_id": None,
            **extra,
        }
    )


async def wait_for_result(output: list[dict[str, Any]], request_id: str, timeout: float = 5.0) -> None:
    """Wait until the terminal result frame of a request is captured.

    Args:
        output: Captured frame list.
        request_id: Identifier of the request to wait for.
        timeout: Maximum seconds to wait before failing.
    """
    import asyncio

    deadline = asyncio.get_running_loop().time() + timeout
    while asyncio.get_running_loop().time() < deadline:
        if any(frame.get("type") == "result" and frame.get("request_id") == request_id for frame in output):
            return
        await asyncio.sleep(0.02)
    raise AssertionError(f"Result frame for request {request_id} was not produced")


async def wait_for_frame_type(
    output: list[dict[str, Any]], frame_type: str, timeout: float = 5.0, **match: Any
) -> None:
    """Wait until a frame of the given type matching the filters is captured.

    Args:
        output: Captured frame list.
        frame_type: The ``type`` field to wait for.
        timeout: Maximum seconds to wait before failing.
        **match: Extra frame fields that must match exactly.
    """
    import asyncio

    deadline = asyncio.get_running_loop().time() + timeout
    while asyncio.get_running_loop().time() < deadline:
        for frame in output:
            if frame.get("type") != frame_type:
                continue
            if all(frame.get(key) == value for key, value in match.items()):
                return
        await asyncio.sleep(0.02)
    raise AssertionError(f"Frame of type {frame_type!r} matching {match} was not produced")


def attachments_of(output: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return only the attachment frames from the captured output.

    Args:
        output: Captured frame list.

    Returns:
        The attachment frames in wire order.
    """
    return [frame for frame in output if frame.get("type") == "attachment"]


def errors_of(output: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return only the error frames from the captured output.

    Args:
        output: Captured frame list.

    Returns:
        The error frames in wire order.
    """
    return [frame for frame in output if frame.get("type") == "error"]


@pytest.fixture
def attachment_dirs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Redirect attachment storage into a temporary directory.

    Args:
        tmp_path: Pytest temporary directory.
        monkeypatch: Pytest monkeypatch helper.

    Returns:
        The temporary data root now backing the attachment storage.
    """
    monkeypatch.setattr(attachment_storage.application_settings, "local_data_path", str(tmp_path))
    return tmp_path


def make_prompt_calling(
    coro_factory: Any,
) -> Any:
    """Build a ``handle_user_prompt`` replacement invoking the given factory.

    Args:
        coro_factory: Callable receiving the interface, returning an
            awaitable performing the turn's interface calls.

    Returns:
        An async handler compatible with the patched ``handle_user_prompt``.
    """

    async def fake_prompt(interface: StdioInterface) -> None:
        await coro_factory(interface)

    return fake_prompt


async def test_ready_frame_advertises_media_capability() -> None:
    """The backend advertises media support in the ready frame."""
    instance, output = runner()
    await instance._handle_message(initialize(MEDIA_CAPABILITIES))
    assert output[0] == READY_FRAME
    assert instance._media_enabled is True


async def test_ready_frame_without_media_capability_still_accepted() -> None:
    """A client without the media capability gets a normal handshake."""
    instance, output = runner()
    await instance._handle_message(initialize({"background_messages": True}))
    assert output[0] == READY_FRAME
    assert instance._media_enabled is False


async def test_live_attachment_frame_shape(attachment_dirs: Path) -> None:
    """An interactive media send emits a correlated attachment frame."""
    instance, output = runner()
    await instance._handle_message(initialize(MEDIA_CAPABILITIES))
    captured_interfaces: list[StdioInterface] = []

    async def send_audio(interface: StdioInterface) -> None:
        captured_interfaces.append(interface)
        await interface.send_audio(b"fake-bytes", title="morning mix")

    with patch("chibi.interfaces.stdio_runner.handle_user_prompt", make_prompt_calling(send_audio)):
        await run_request(instance, "req-live", 42)
        await wait_for_result(output, "req-live")
    await instance.drain_attachments()

    frames = attachments_of(output)
    assert len(frames) == 1
    frame = frames[0]
    assert frame["type"] == "attachment"
    assert frame["request_id"] == "req-live"
    assert frame["thread_id"] == 42
    assert frame["message_id"] is None
    assert frame["kind"] == "audio"
    assert frame["source"] == "file"
    assert frame["filename"] == "morning mix"
    assert frame["size"] == len(b"fake-bytes")
    assert frame["caption"] is None
    stored = Path(frame["payload"])
    assert stored.exists()
    assert stored.read_bytes() == b"fake-bytes"
    assert str(attachment_dirs / "media") in frame["payload"]
    # The metadata is recorded on the interface for turn persistence.
    metas = captured_interfaces[0].media_attachments
    assert len(metas) == 1
    assert metas[0].path == frame["payload"]


async def test_attachment_frames_precede_result_frame(attachment_dirs: Path) -> None:
    """Live attachment frames drain before the terminal result frame."""
    instance, output = runner()
    await instance._handle_message(initialize(MEDIA_CAPABILITIES))

    async def send_image(interface: StdioInterface) -> None:
        buffer = BytesIO(b"png-bytes")
        buffer.name = "chart.png"
        await interface.send_images([buffer])

    with patch("chibi.interfaces.stdio_runner.handle_user_prompt", make_prompt_calling(send_image)):
        await run_request(instance, "req-order", 7)
        await wait_for_result(output, "req-order")
    await instance.drain_attachments()

    types = [frame["type"] for frame in output]
    assert "attachment" in types
    assert types.index("attachment") < types.index("result")
    # A BytesIO image must never leak its object repr into the result text.
    result = next(frame for frame in output if frame["type"] == "result")
    assert "BytesIO" not in result["content"]
    assert "png-bytes" not in result["content"]


async def test_send_images_legacy_text_without_media_capability() -> None:
    """Without the media capability, send_images keeps its text behavior."""
    responses: list[str] = []
    interface = StdioInterface(
        42,
        "hi",
        {},
        responses.append,
        background_emit=None,
        delta_emit=None,
        attachment_emit=None,
    )
    await interface.send_images(["http://example.com/cat.png"])
    assert responses == ["http://example.com/cat.png"]


async def test_send_images_without_media_capability_returns_empty_list() -> None:
    """The no-capability fallback persists nothing and returns an empty list."""
    responses: list[str] = []
    interface = StdioInterface(
        42,
        "hi",
        {},
        responses.append,
        background_emit=None,
        delta_emit=None,
        attachment_emit=None,
    )
    assert await interface.send_images(["http://example.com/cat.png"]) == []
    assert interface.media_attachments == []


async def test_send_images_returns_persisted_metadata(attachment_dirs: Path) -> None:
    """send_images returns the metadata of every image written to the media store."""
    instance, output = runner()
    await instance._handle_message(initialize(MEDIA_CAPABILITIES))
    returned: list[list[AttachmentMeta]] = []

    async def send_images(interface: StdioInterface) -> None:
        buffer = BytesIO(b"png-bytes")
        buffer.name = "chart.png"
        returned.append(await interface.send_images([buffer]))

    with patch("chibi.interfaces.stdio_runner.handle_user_prompt", make_prompt_calling(send_images)):
        await run_request(instance, "req-meta", 42)
        await wait_for_result(output, "req-meta")
    await instance.drain_attachments()

    metas = returned[0]
    assert len(metas) == 1
    stored = Path(metas[0].path)
    assert stored.exists()
    assert stored.read_bytes() == b"png-bytes"
    assert metas[0].kind == "image"
    assert metas[0].filename == "chart.png"


async def test_deliver_media_returns_created_metadata(attachment_dirs: Path) -> None:
    """_deliver_media hands back the metadata it recorded on the interface."""
    instance, output = runner()
    await instance._handle_message(initialize(MEDIA_CAPABILITIES))
    captured: list[AttachmentMeta | None] = []

    async def deliver(interface: StdioInterface) -> None:
        meta = await interface._deliver_media(b"bytes", filename="note.txt", mime_type=None, kind="file", caption=None)
        captured.append(meta)

    with patch("chibi.interfaces.stdio_runner.handle_user_prompt", make_prompt_calling(deliver)):
        await run_request(instance, "req-deliver", 42)
        await wait_for_result(output, "req-deliver")
    await instance.drain_attachments()

    meta = captured[0]
    assert meta is not None
    assert Path(meta.path).exists()
    assert meta.kind == "file"
    assert meta.filename == "note.txt"


async def test_scheduler_send_images_returns_persisted_metadata(attachment_dirs: Path) -> None:
    """The scheduler mixin returns the metadata of the images it saved."""
    instance, output = runner()
    await instance._handle_message(initialize(MEDIA_CAPABILITIES))
    instance._session_threads.add(42)
    interface = StdioSchedulerInterface(
        user_id=IDE_STORAGE_ID, storage_id=IDE_STORAGE_ID, chat_id=IDE_STORAGE_ID, thread_id=42
    )
    metas = await interface.send_images([BytesIO(b"img-bytes")])
    await instance.drain_attachments()

    assert len(metas) == 1
    assert Path(metas[0].path).exists()
    assert Path(metas[0].path).read_bytes() == b"img-bytes"
    assert len(attachments_of(output)) == 1


async def test_scheduler_send_images_without_media_capability_returns_empty_list(attachment_dirs: Path) -> None:
    """The scheduler fallback persists nothing and returns an empty list."""
    instance, _output = runner()
    await instance._handle_message(initialize({"background_messages": True}))
    interface = StdioSchedulerInterface(
        user_id=IDE_STORAGE_ID, storage_id=IDE_STORAGE_ID, chat_id=IDE_STORAGE_ID, thread_id=42
    )
    assert await interface.send_images([BytesIO(b"img-bytes")]) == []
    assert interface.media_attachments == []


async def test_scheduler_attachment_frame_has_nullable_request_id(attachment_dirs: Path) -> None:
    """Scheduled-turn media rides the attachment path without a request id."""
    instance, output = runner()
    await instance._handle_message(initialize(MEDIA_CAPABILITIES))
    # The scheduler emitter is registered at handshake only for media clients;
    # the thread must have been seen in the session (stale-thread policy).
    instance._session_threads.add(42)
    interface = StdioSchedulerInterface(
        user_id=IDE_STORAGE_ID, storage_id=IDE_STORAGE_ID, chat_id=IDE_STORAGE_ID, thread_id=42
    )
    await interface.send_audio(b"scheduled-audio", title="daily brief")
    await instance.drain_attachments()

    frames = attachments_of(output)
    assert len(frames) == 1
    frame = frames[0]
    assert frame["type"] == "attachment"
    assert frame["request_id"] is None
    assert frame["thread_id"] == 42
    assert frame["message_id"] is None
    assert frame["kind"] == "audio"
    assert frame["source"] == "file"


async def test_scheduler_media_delivery_requires_session_thread(attachment_dirs: Path) -> None:
    """Scheduled media for a thread unknown to the session is dropped."""
    instance, output = runner()
    await instance._handle_message(initialize(MEDIA_CAPABILITIES))
    interface = StdioSchedulerInterface(
        user_id=IDE_STORAGE_ID, storage_id=IDE_STORAGE_ID, chat_id=IDE_STORAGE_ID, thread_id=999
    )
    await interface.send_audio(b"stale-thread-audio", title="stale")
    await instance.drain_attachments()
    assert attachments_of(output) == []
    # But the metadata is still recorded for the get_attachments recovery path.
    assert len(interface.media_attachments) == 1


async def test_scheduler_media_without_media_capability_is_recorded_not_raised(attachment_dirs: Path) -> None:
    """A scheduler turn on a non-media client no longer raises NotImplementedError."""
    instance, output = runner()
    await instance._handle_message(initialize({"background_messages": True}))
    interface = StdioSchedulerInterface(
        user_id=IDE_STORAGE_ID, storage_id=IDE_STORAGE_ID, chat_id=IDE_STORAGE_ID, thread_id=42
    )
    await interface.send_video(b"video-bytes", title="clip")
    await interface.send_audio(b"audio-bytes", title="sound")
    await interface.send_document(b"doc-bytes", filename="notes.txt")
    await interface.send_images([BytesIO(b"img-bytes")])
    assert attachments_of(output) == []
    # Audio, video and document metadata is still recorded for history
    # recovery; the legacy image fallback records nothing.
    assert len(interface.media_attachments) == 3


async def test_scheduler_attachment_emitter_cleared_after_session() -> None:
    """The session-level attachment emitter is unregistered on shutdown."""
    instance, output = runner()
    await instance._handle_message(initialize(MEDIA_CAPABILITIES))
    assert instance._media_enabled is True
    instance._stopping = True
    from chibi.interfaces.scheduler_interface import get_stdio_attachment_emitter

    assert get_stdio_attachment_emitter() is not None
    # Simulate the runner teardown path.
    clear_stdio_attachment_emitter()
    assert get_stdio_attachment_emitter() is None


async def test_get_attachments_returns_thread_history(attachment_dirs: Path) -> None:
    """The get_attachments command answers with persisted thread attachments."""
    instance, output = runner()
    await instance._handle_message(initialize(MEDIA_CAPABILITIES))

    entries = [
        {
            "message_id": 1,
            "role": "user",
            "kind": "image",
            "mime_type": "image/png",
            "filename": "photo.png",
            "size": 10,
            "source": "file",
            "payload": "/data/uploads/a/b.png",
            "caption": None,
        }
    ]

    async def fake_attachments(storage_id: int, thread_id: int) -> list[dict[str, Any]]:
        assert storage_id == IDE_STORAGE_ID
        assert thread_id == 42
        return entries

    with patch.object(stdio_runner_module, "_get_thread_attachments", fake_attachments):
        await instance._handle_message({"type": "get_attachments", "request_id": "r1", "thread_id": 42})

    frames = [frame for frame in output if frame.get("type") == "attachments_result"]
    assert len(frames) == 1
    frame = frames[0]
    assert frame["request_id"] == "r1"
    assert frame["thread_id"] == 42
    assert frame["attachments"] == entries


async def test_get_attachments_requires_media_capability() -> None:
    """Without the media capability the command is an unknown message."""
    instance, output = runner()
    await instance._handle_message(initialize({"background_messages": True}))
    await instance._handle_message({"type": "get_attachments", "request_id": "r1", "thread_id": 42})
    errors = errors_of(output)
    assert len(errors) == 1
    assert errors[0]["code"] == "unknown_message"


async def test_get_attachments_validates_thread_id() -> None:
    """A malformed thread id is rejected with a malformed_request error."""
    instance, output = runner()
    await instance._handle_message(initialize(MEDIA_CAPABILITIES))
    await instance._handle_message({"type": "get_attachments", "request_id": "r1", "thread_id": -1})
    errors = errors_of(output)
    assert len(errors) == 1
    assert errors[0]["code"] == "malformed_request"


async def test_get_thread_attachments_redis_roundtrip(attachment_dirs: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Attachments persisted on messages are collected through real storage."""
    fake = FakeAsyncRedis()

    async def fake_create(cls: Any, url: str, password: Any = None, db: int = 0) -> RedisStorage:
        instance = cls(url, password, db)
        instance.redis = fake
        return instance

    monkeypatch.setattr(RedisStorage, "create", classmethod(fake_create), raising=True)
    storage = await RedisStorage.create("redis://localhost", None, 0)
    try:
        await storage.redis.flushdb()
        user = User(id=IDE_STORAGE_ID)
        upload_meta = AttachmentMeta(
            path="/data/uploads/a/b.png", filename="photo.png", mime_type="image/png", size=10, kind="image"
        )
        media_meta = AttachmentMeta(
            path="/data/media/a/c.mp3", filename="song.mp3", mime_type="audio/mpeg", size=20, kind="audio"
        )
        user_message = Message(role="user", content="look", attachments=[upload_meta])
        await storage.add_message(user=user, message=user_message, thread_id=42)
        await storage.add_message(
            user=user,
            message=Message(role="assistant", content="done", attachments=[media_meta]),
            thread_id=42,
        )
        await storage.add_message(user=user, message=Message(role="user", content="no attachments"), thread_id=42)

        result = await stdio_runner_module._get_thread_attachments.__wrapped__(
            storage, storage_id=IDE_STORAGE_ID, thread_id=42
        )
        assert len(result) == 2
        assert result[0]["message_id"] == user_message.id  # ids are ints from storage
        assert result[0]["role"] == "user"
        assert result[0]["kind"] == "image"
        assert result[0]["payload"] == "/data/uploads/a/b.png"
        assert result[1]["role"] == "assistant"
        assert result[1]["kind"] == "audio"
    finally:
        await storage.redis.flushdb()


async def test_request_uploads_validated_and_renamed(attachment_dirs: Path) -> None:
    """Request attachments are validated and renamed to backend uuid names."""
    uploads_root = attachment_dirs / "uploads" / str(IDE_STORAGE_ID) / "42"
    uploads_root.mkdir(parents=True)
    original = uploads_root / "report.pdf"
    original.write_bytes(b"%PDF-1.4 fake")

    instance, output = runner()
    await instance._handle_message(initialize(MEDIA_CAPABILITIES))
    captured: list[StdioInterface] = []

    async def grab(interface: StdioInterface) -> None:
        captured.append(interface)

    with patch("chibi.interfaces.stdio_runner.handle_user_prompt", make_prompt_calling(grab)):
        await run_request(
            instance,
            "req-up",
            42,
            attachments=[{"path": str(original), "filename": "report.pdf", "mime_type": "application/pdf", "size": 13}],
        )
        await wait_for_result(output, "req-up")

    assert errors_of(output) == []
    assert not original.exists()  # renamed away
    uploads = captured[0].uploaded_attachments
    assert uploads is not None and len(uploads) == 1
    meta = uploads[0]
    assert meta.filename == "report.pdf"
    assert meta.mime_type == "application/pdf"
    assert meta.kind == "file"
    stored = Path(meta.path)
    assert stored.parent == uploads_root
    assert stored.name != "report.pdf"  # backend-minted uuid name
    assert stored.read_bytes() == b"%PDF-1.4 fake"


async def test_request_upload_outside_root_rejected(attachment_dirs: Path) -> None:
    """An upload path outside the uploads root fails the request."""
    outside = attachment_dirs / "evil.txt"
    outside.write_bytes(b"nope")

    instance, output = runner()
    await instance._handle_message(initialize(MEDIA_CAPABILITIES))
    with patch("chibi.interfaces.stdio_runner.handle_user_prompt") as fake_prompt:
        await run_request(
            instance,
            "req-bad",
            42,
            attachments=[{"path": str(outside), "filename": "evil.txt"}],
        )
        await wait_for_frame_type(output, "error", request_id="req-bad")
    fake_prompt.assert_not_called()
    errors = errors_of(output)
    assert len(errors) == 1
    assert errors[0]["code"] == "invalid_request"
    assert "rejected" in errors[0]["message"]


async def test_request_upload_cap_rejected(attachment_dirs: Path) -> None:
    """More than the per-message attachment cap fails the request."""
    uploads_root = attachment_dirs / "uploads" / str(IDE_STORAGE_ID) / "42"
    uploads_root.mkdir(parents=True)
    paths = []
    for index in range(attachment_storage.MAX_ATTACHMENTS_PER_MESSAGE + 1):
        path = uploads_root / f"file{index}.txt"
        path.write_bytes(b"x")
        paths.append({"path": str(path), "filename": path.name})

    instance, output = runner()
    await instance._handle_message(initialize(MEDIA_CAPABILITIES))
    with patch("chibi.interfaces.stdio_runner.handle_user_prompt") as fake_prompt:
        await run_request(instance, "req-cap", 42, attachments=paths)
        await wait_for_frame_type(output, "error", request_id="req-cap")
    fake_prompt.assert_not_called()
    errors = errors_of(output)
    assert len(errors) == 1
    assert errors[0]["code"] == "invalid_request"


async def test_request_malformed_attachments_rejected() -> None:
    """A non-list attachments payload is a malformed request."""
    instance, output = runner()
    await instance._handle_message(initialize(MEDIA_CAPABILITIES))
    with patch("chibi.interfaces.stdio_runner.handle_user_prompt") as fake_prompt:
        await run_request(instance, "req-mal", 42, attachments="not-a-list")
        await wait_for_frame_type(output, "error", request_id="req-mal")
    fake_prompt.assert_not_called()
    errors = errors_of(output)
    assert len(errors) == 1
    assert errors[0]["code"] == "malformed_request"


async def test_url_fallback_attachment_when_download_fails(
    attachment_dirs: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failed URL download degrades to a url-source attachment."""

    async def fail_download(url: str) -> bytes | None:
        return None

    monkeypatch.setattr("chibi.services.providers.tools.utils.download", fail_download)
    interface = StdioSchedulerInterface(
        user_id=IDE_STORAGE_ID, storage_id=IDE_STORAGE_ID, chat_id=IDE_STORAGE_ID, thread_id=42
    )
    captured: list[dict[str, Any]] = []

    async def emitter(thread_id: int, payload: dict[str, Any]) -> None:
        captured.append(payload)

    set_stdio_attachment_emitter(emitter)
    try:
        metas = await interface.send_images(["https://example.com/remote-image.png"])
    finally:
        clear_stdio_attachment_emitter()
    # The URL payload persisted nothing on disk, so no metadata is reported.
    assert metas == []
    assert len(captured) == 1
    payload = captured[0]
    assert payload["source"] == "url"
    assert payload["payload"] == "https://example.com/remote-image.png"
    assert payload["kind"] == "image"
    assert interface.media_attachments[0].path == "https://example.com/remote-image.png"


async def test_url_download_lands_in_media_storage(attachment_dirs: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A successful URL download is stored as a file attachment."""

    async def fake_download(url: str) -> bytes | None:
        return b"image-bytes"

    monkeypatch.setattr("chibi.services.providers.tools.utils.download", fake_download)
    instance, output = runner()
    await instance._handle_message(initialize(MEDIA_CAPABILITIES))

    async def send_image(interface: StdioInterface) -> None:
        await interface.send_images(["https://example.com/diagram.png"])

    with patch("chibi.interfaces.stdio_runner.handle_user_prompt", make_prompt_calling(send_image)):
        await run_request(instance, "req-url", 42)
        await wait_for_result(output, "req-url")
    await instance.drain_attachments()

    frames = attachments_of(output)
    assert len(frames) == 1
    frame = frames[0]
    assert frame["source"] == "file"
    assert Path(frame["payload"]).read_bytes() == b"image-bytes"
    assert frame["filename"].endswith(".png")


def test_attachment_frame_payload_is_json_serializable() -> None:
    """The attachment frame body survives a JSONL round trip."""
    from chibi.interfaces.attachment_delivery import attachment_frame_payload

    meta = AttachmentMeta(path="/data/media/a/x.mp4", filename="clip.mp4", mime_type="video/mp4", size=5, kind="video")
    payload = attachment_frame_payload(meta, caption="hello")
    encoded = json.dumps(payload)
    decoded = json.loads(encoded)
    assert decoded["kind"] == "video"
    assert decoded["caption"] == "hello"
    assert decoded["payload"] == "/data/media/a/x.mp4"
