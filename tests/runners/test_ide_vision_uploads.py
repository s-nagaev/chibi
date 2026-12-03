"""Runner wiring of upload vision for the IDE stdio transport.

Covers the describe-then-reference step inside ``_run_request``: image
uploads stage the caption JSON before the turn runs, oversized or
unsupported images stay plain attachments, and a failing vision provider
degrades without failing the request.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest

import chibi.interfaces.stdio_runner as stdio_runner_module
from chibi.constants import IDE_STORAGE_ID
from chibi.interfaces.scheduler_interface import clear_stdio_attachment_emitter
from chibi.interfaces.stdio_interface import StdioInterface
from chibi.interfaces.stdio_runner import PROTOCOL_VERSION, StdioRunner
from chibi.schemas.app import VisionResultSchema
from chibi.storage import attachments as attachment_storage


@pytest.fixture(autouse=True)
def _clean_stdio_attachment_emitter() -> Iterator[None]:
    """Reset the module-level stdio attachment emitter after each test."""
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


def initialize() -> dict[str, Any]:
    """Build an initialize message without optional capabilities.

    Returns:
        A protocol initialize message.
    """
    return {"type": "initialize", "protocol_version": PROTOCOL_VERSION}


async def run_request(instance: StdioRunner, request_id: str, thread_id: int, **extra: Any) -> None:
    """Send one protocol request through the runner.

    Args:
        instance: Runner under test.
        request_id: Request identifier.
        thread_id: Thread identifier.
        **extra: Additional request fields (e.g. ``attachments``, ``prompt``).
    """
    message: dict[str, Any] = {
        "type": "request",
        "request_id": request_id,
        "thread_id": thread_id,
        "workspace_root": "/tmp",
        "active_file": None,
        "selection": None,
        "cursor_position": None,
        "language_id": None,
        **extra,
    }
    message.setdefault("prompt", "hi")
    await instance._handle_message(message)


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


def errors_of(output: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return only the error frames from the captured output.

    Args:
        output: Captured frame list.

    Returns:
        The error frames in wire order.
    """
    return [frame for frame in output if frame.get("type") == "error"]


def vision_result() -> VisionResultSchema:
    """Build a successful vision side-call result.

    Returns:
        The vision provider result schema.
    """
    return VisionResultSchema(short_description="a red square", full_description="a big red square", text=None)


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


async def test_image_upload_stages_caption_before_turn(attachment_dirs: Path) -> None:
    """A vision-eligible upload is described and the caption reaches the turn."""
    uploads_root = attachment_dirs / "uploads" / str(IDE_STORAGE_ID) / "7"
    uploads_root.mkdir(parents=True)
    image = uploads_root / "photo.png"
    image.write_bytes(b"fake-png")

    instance, output = runner()
    await instance._handle_message(initialize())
    captured: list[StdioInterface] = []

    async def grab(interface: StdioInterface) -> None:
        captured.append(interface)

    with (
        patch("chibi.interfaces.stdio_runner.handle_user_prompt", side_effect=grab),
        patch("chibi.services.bot.describe_image", new=AsyncMock(return_value=vision_result())),
    ):
        await run_request(
            instance,
            "req-vis",
            7,
            prompt="what is this?",
            attachments=[{"path": str(image), "filename": "photo.png", "mime_type": "image/png", "size": 8}],
        )
        await wait_for_result(output, "req-vis")

    assert errors_of(output) == []
    assert not image.exists()  # renamed to the backend uuid name
    meta = captured[0].uploaded_attachments
    assert meta is not None and len(meta) == 1
    caption = json.loads(await captured[0].get_caption() or "{}")
    assert caption["user_caption"] == "what is this?"
    assert caption["images"] == [{"filename": "photo.png", "path": meta[0].path, "short_description": "a red square"}]


async def test_vision_failure_degrades_and_turn_still_runs(attachment_dirs: Path) -> None:
    """A failing vision provider never fails the request."""
    uploads_root = attachment_dirs / "uploads" / str(IDE_STORAGE_ID) / "11"
    uploads_root.mkdir(parents=True)
    image = uploads_root / "photo.png"
    image.write_bytes(b"fake-png")

    instance, output = runner()
    await instance._handle_message(initialize())
    captured: list[StdioInterface] = []

    async def grab(interface: StdioInterface) -> None:
        captured.append(interface)

    with (
        patch("chibi.interfaces.stdio_runner.handle_user_prompt", side_effect=grab),
        patch(
            "chibi.services.bot.describe_image",
            new=AsyncMock(side_effect=ValueError("No vision-ready provider found.")),
        ),
    ):
        await run_request(
            instance,
            "req-degrade",
            11,
            prompt="what is this?",
            attachments=[{"path": str(image), "filename": "photo.png", "mime_type": "image/png", "size": 8}],
        )
        await wait_for_result(output, "req-degrade")

    assert errors_of(output) == []
    meta = captured[0].uploaded_attachments
    assert meta is not None
    caption = json.loads(await captured[0].get_caption() or "{}")
    assert caption["images"] == [{"filename": "photo.png", "path": meta[0].path, "short_description": None}]


async def test_oversized_upload_skips_vision(attachment_dirs: Path) -> None:
    """An image over the reference cap attaches without vision and without a caption.

    The cap is patched small instead of writing a >10 MB file; the real 10 MB
    boundary is covered at the helper level (``tests/services/test_upload_vision.py``).
    """
    uploads_root = attachment_dirs / "uploads" / str(IDE_STORAGE_ID) / "13"
    uploads_root.mkdir(parents=True)
    image = uploads_root / "huge.png"
    image.write_bytes(b"fake-png-but-over-the-patched-cap")

    instance, output = runner()
    await instance._handle_message(initialize())
    captured: list[StdioInterface] = []

    async def grab(interface: StdioInterface) -> None:
        captured.append(interface)

    describe = AsyncMock(return_value=vision_result())
    with (
        patch("chibi.interfaces.stdio_runner.handle_user_prompt", side_effect=grab),
        patch("chibi.services.bot.describe_image", new=describe),
        patch("chibi.services.bot.MAX_REFERENCE_IMAGE_BYTES", 4),
    ):
        await run_request(
            instance,
            "req-huge",
            13,
            attachments=[{"path": str(image), "filename": "huge.png", "mime_type": "image/png"}],
        )
        await wait_for_result(output, "req-huge")

    assert errors_of(output) == []
    describe.assert_not_called()
    assert await captured[0].get_caption() is None
    # The upload itself is still validated and recorded for the turn.
    assert captured[0].uploaded_attachments is not None


async def test_plain_file_upload_skips_vision(attachment_dirs: Path) -> None:
    """A non-image upload never triggers the vision describe call."""
    uploads_root = attachment_dirs / "uploads" / str(IDE_STORAGE_ID) / "15"
    uploads_root.mkdir(parents=True)
    document = uploads_root / "report.pdf"
    document.write_bytes(b"%PDF-1.4 fake")

    instance, output = runner()
    await instance._handle_message(initialize())
    captured: list[StdioInterface] = []

    async def grab(interface: StdioInterface) -> None:
        captured.append(interface)

    describe = AsyncMock(return_value=vision_result())
    with (
        patch("chibi.interfaces.stdio_runner.handle_user_prompt", side_effect=grab),
        patch("chibi.services.bot.describe_image", new=describe),
    ):
        await run_request(
            instance,
            "req-pdf",
            15,
            attachments=[{"path": str(document), "filename": "report.pdf", "mime_type": "application/pdf"}],
        )
        await wait_for_result(output, "req-pdf")

    assert errors_of(output) == []
    describe.assert_not_called()
    assert await captured[0].get_caption() is None


def test_runner_imports_vision_helper() -> None:
    """The describe-then-reference helper is wired into the runner module."""
    assert stdio_runner_module.handle_upload_vision.__name__ == "handle_upload_vision"


async def test_empty_prompt_with_image_upload_is_accepted(attachment_dirs: Path) -> None:
    """An empty prompt with attachments passes validation and stages the vision caption.

    A desktop image-only message mirrors the caption-less Telegram photo:
    the files carry the request, the turn runs, and the caption is staged
    with the no-data marker.
    """
    uploads_root = attachment_dirs / "uploads" / str(IDE_STORAGE_ID) / "21"
    uploads_root.mkdir(parents=True)
    image = uploads_root / "photo.png"
    image.write_bytes(b"fake-png")

    instance, output = runner()
    await instance._handle_message(initialize())
    captured: list[StdioInterface] = []

    async def grab(interface: StdioInterface) -> None:
        captured.append(interface)

    with (
        patch("chibi.interfaces.stdio_runner.handle_user_prompt", side_effect=grab),
        patch("chibi.services.bot.describe_image", new=AsyncMock(return_value=vision_result())),
    ):
        await run_request(
            instance,
            "req-image-only",
            21,
            prompt="",
            attachments=[{"path": str(image), "filename": "photo.png", "mime_type": "image/png", "size": 8}],
        )
        await wait_for_result(output, "req-image-only")

    assert errors_of(output) == []
    assert captured, "the turn must be dispatched to handle_user_prompt"
    meta = captured[0].uploaded_attachments
    assert meta is not None and len(meta) == 1
    caption = json.loads(await captured[0].get_caption() or "{}")
    assert caption["user_caption"] == "no data"
    assert caption["images"] == [{"filename": "photo.png", "path": meta[0].path, "short_description": "a red square"}]


async def test_empty_prompt_with_plain_attachment_is_accepted(attachment_dirs: Path) -> None:
    """An empty prompt with a non-image attachment still dispatches the turn."""
    uploads_root = attachment_dirs / "uploads" / str(IDE_STORAGE_ID) / "23"
    uploads_root.mkdir(parents=True)
    document = uploads_root / "report.pdf"
    document.write_bytes(b"%PDF-1.4 fake")

    instance, output = runner()
    await instance._handle_message(initialize())
    captured: list[StdioInterface] = []

    async def grab(interface: StdioInterface) -> None:
        captured.append(interface)

    with (
        patch("chibi.interfaces.stdio_runner.handle_user_prompt", side_effect=grab),
        patch("chibi.services.bot.describe_image", new=AsyncMock(return_value=vision_result())),
    ):
        await run_request(
            instance,
            "req-file-only",
            23,
            prompt="",
            attachments=[{"path": str(document), "filename": "report.pdf", "mime_type": "application/pdf"}],
        )
        await wait_for_result(output, "req-file-only")

    assert errors_of(output) == []
    assert captured, "the turn must be dispatched to handle_user_prompt"
    assert await captured[0].get_caption() is None


async def test_empty_prompt_without_attachments_is_rejected() -> None:
    """An empty prompt without attachments keeps the malformed_request rejection."""
    instance, output = runner()
    await instance._handle_message(initialize())

    await run_request(instance, "req-empty", 25, prompt="")

    errors = errors_of(output)
    assert [error["code"] for error in errors] == ["malformed_request"]
    assert not any(frame.get("type") == "result" for frame in output)


async def test_empty_prompt_with_empty_attachment_list_is_rejected() -> None:
    """An empty prompt with an empty attachment list stays malformed."""
    instance, output = runner()
    await instance._handle_message(initialize())

    await run_request(instance, "req-empty-list", 27, prompt="", attachments=[])

    errors = errors_of(output)
    assert [error["code"] for error in errors] == ["malformed_request"]
    assert not any(frame.get("type") == "result" for frame in output)
