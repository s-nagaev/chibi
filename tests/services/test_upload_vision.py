"""Vision describe-then-reference coverage for desktop image uploads.

Covers the ``handle_upload_vision`` helper (eligibility, caption staging,
silent degradation) and the coexistence of the caption turn payload with the
structured ``attachments`` block inside the ``role="user"`` prompt message.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import AsyncMock

import pytest

import chibi.config  # noqa: F401
from chibi.interfaces.stdio_interface import StdioInterface
from chibi.models import AttachmentMeta
from chibi.schemas.app import ChatResponseSchema, UsageSchema, VisionResultSchema
from chibi.services import bot as bot_module
from chibi.services.bot import handle_upload_vision
from chibi.services.providers.tools.media import MAX_REFERENCE_IMAGE_BYTES
from chibi.services.user import apply_prompt_attachments, get_llm_chat_completion_answer
from chibi.storage import attachments as attachment_storage


def make_image_meta(path: str, size: int = 9, mime_type: str = "image/png") -> AttachmentMeta:
    """Build upload metadata for a stored image.

    Args:
        path: Storage path of the renamed upload.
        size: Attachment size in bytes.
        mime_type: Attachment MIME type.

    Returns:
        The attachment metadata as produced by the upload validation.
    """
    return AttachmentMeta(path=path, filename=Path(path).name, mime_type=mime_type, size=size, kind="image")


def make_file_meta(path: str) -> AttachmentMeta:
    """Build upload metadata for a plain (non-image) upload.

    Args:
        path: Storage path of the renamed upload.

    Returns:
        The attachment metadata as produced by the upload validation.
    """
    return AttachmentMeta(path=path, filename=Path(path).name, mime_type="application/pdf", size=13, kind="file")


def vision_result(short_description: str = "a red square") -> VisionResultSchema:
    """Build a vision side-call result.

    Args:
        short_description: Short description to return.

    Returns:
        The vision provider result schema.
    """
    return VisionResultSchema(short_description=short_description, full_description="a big red square", text=None)


def make_interface(prompt: str = "hi") -> StdioInterface:
    """Create a stdio interface for the helper tests.

    Args:
        prompt: The typed prompt of the request.

    Returns:
        The interface instance.
    """
    return StdioInterface(42, prompt, {}, lambda text: None)


async def test_eligible_image_is_described_and_caption_staged(tmp_path: Path) -> None:
    """A vision-eligible upload is described and the caption JSON is staged."""
    uploads_root = tmp_path / "uploads"
    uploads_root.mkdir()
    image = uploads_root / "img.png"
    image.write_bytes(b"png-bytes")
    interface = make_interface("what is this?")

    describe = AsyncMock(return_value=vision_result())
    with pytest.MonkeyPatch.context() as patcher:
        patcher.setattr(bot_module, "describe_image", describe)
        await handle_upload_vision(
            interface=interface,
            attachments=[make_image_meta(str(image))],
            prompt="what is this?",
        )

    describe.assert_awaited_once()
    assert describe.await_args is not None
    assert describe.await_args.kwargs["image"] == b"png-bytes"
    assert describe.await_args.kwargs["mime_type"] == "image/png"
    caption = json.loads(await interface.get_caption() or "{}")
    assert caption["user_caption"] == "what is this?"
    assert caption["images"] == [{"filename": "img.png", "path": str(image), "short_description": "a red square"}]


async def test_caption_embeds_no_data_marker_without_prompt(tmp_path: Path) -> None:
    """An image-only request stages the caption with the Telegram no-data marker."""
    image = tmp_path / "img.png"
    image.write_bytes(b"png-bytes")
    interface = make_interface("")

    with pytest.MonkeyPatch.context() as patcher:
        patcher.setattr(bot_module, "describe_image", AsyncMock(return_value=vision_result()))
        await handle_upload_vision(interface=interface, attachments=[make_image_meta(str(image))], prompt="")

    caption = json.loads(await interface.get_caption() or "{}")
    assert caption["user_caption"] == "no data"


async def test_oversized_metadata_attaches_without_vision(tmp_path: Path) -> None:
    """An image over the reference cap is a plain attachment: no describe, no caption."""
    image = tmp_path / "big.png"
    image.write_bytes(b"png-bytes")
    interface = make_interface("hi")

    describe = AsyncMock(return_value=vision_result())
    with pytest.MonkeyPatch.context() as patcher:
        patcher.setattr(bot_module, "describe_image", describe)
        await handle_upload_vision(
            interface=interface,
            attachments=[make_image_meta(str(image), size=MAX_REFERENCE_IMAGE_BYTES + 1)],
            prompt="hi",
        )

    describe.assert_not_called()
    assert await interface.get_caption() is None


async def test_unsupported_mime_attaches_without_vision(tmp_path: Path) -> None:
    """An image format outside the allowed reference types gets no vision."""
    image = tmp_path / "pic.gif"
    image.write_bytes(b"gif-bytes")
    interface = make_interface("hi")

    describe = AsyncMock(return_value=vision_result())
    with pytest.MonkeyPatch.context() as patcher:
        patcher.setattr(bot_module, "describe_image", describe)
        await handle_upload_vision(
            interface=interface,
            attachments=[make_image_meta(str(image), mime_type="image/gif")],
            prompt="hi",
        )

    describe.assert_not_called()
    assert await interface.get_caption() is None


async def test_non_image_upload_gets_no_vision(tmp_path: Path) -> None:
    """A plain file upload never triggers the vision path."""
    document = tmp_path / "report.pdf"
    document.write_bytes(b"%PDF-1.4 fake")
    interface = make_interface("hi")

    describe = AsyncMock(return_value=vision_result())
    with pytest.MonkeyPatch.context() as patcher:
        patcher.setattr(bot_module, "describe_image", describe)
        await handle_upload_vision(interface=interface, attachments=[make_file_meta(str(document))], prompt="hi")

    describe.assert_not_called()
    assert await interface.get_caption() is None


async def test_describe_failure_degrades_without_dropping(tmp_path: Path) -> None:
    """A silent describe failure keeps the caption with an undescribed entry."""
    image = tmp_path / "img.png"
    image.write_bytes(b"png-bytes")
    interface = make_interface("hi")

    with pytest.MonkeyPatch.context() as patcher:
        patcher.setattr(bot_module, "describe_image", AsyncMock(side_effect=ValueError("No vision-ready provider.")))
        await handle_upload_vision(interface=interface, attachments=[make_image_meta(str(image))], prompt="hi")

    caption = json.loads(await interface.get_caption() or "{}")
    assert caption["images"] == [{"filename": "img.png", "path": str(image), "short_description": None}]


async def test_missing_file_degrades_without_dropping(tmp_path: Path) -> None:
    """A vanished file degrades to an undescribed entry instead of failing."""
    interface = make_interface("hi")

    with pytest.MonkeyPatch.context() as patcher:
        patcher.setattr(bot_module, "describe_image", AsyncMock(return_value=vision_result()))
        await handle_upload_vision(
            interface=interface,
            attachments=[make_image_meta(str(tmp_path / "gone.png"))],
            prompt="hi",
        )

    caption = json.loads(await interface.get_caption() or "{}")
    assert caption["images"][0]["short_description"] is None


async def test_disk_resize_recheck_skips_vision(tmp_path: Path) -> None:
    """The backend re-checks the file size on disk before the vision call."""
    image = tmp_path / "img.png"
    image.write_bytes(b"x" * 32)
    interface = make_interface("hi")

    describe = AsyncMock(return_value=vision_result())
    with pytest.MonkeyPatch.context() as patcher:
        patcher.setattr(bot_module, "describe_image", describe)
        patcher.setattr(bot_module, "MAX_REFERENCE_IMAGE_BYTES", 16)
        # The metadata claims a size under the (patched) cap, so the upload
        # passes the eligibility check; the disk re-check must still trip.
        await handle_upload_vision(interface=interface, attachments=[make_image_meta(str(image), size=12)], prompt="hi")

    describe.assert_not_called()
    caption = json.loads(await interface.get_caption() or "{}")
    assert caption["images"][0]["short_description"] is None


async def test_multiple_images_described_in_order(tmp_path: Path) -> None:
    """Every eligible image gets its own caption entry in upload order."""
    first = tmp_path / "a.png"
    first.write_bytes(b"one")
    second = tmp_path / "b.png"
    second.write_bytes(b"two")
    document = tmp_path / "c.pdf"
    document.write_bytes(b"%PDF")
    interface = make_interface("compare")

    describe = AsyncMock(side_effect=[vision_result("left image"), vision_result("right image")])
    with pytest.MonkeyPatch.context() as patcher:
        patcher.setattr(bot_module, "describe_image", describe)
        await handle_upload_vision(
            interface=interface,
            attachments=[
                make_image_meta(str(first)),
                make_file_meta(str(document)),
                make_image_meta(str(second)),
            ],
            prompt="compare",
        )

    assert describe.await_count == 2
    caption = json.loads(await interface.get_caption() or "{}")
    assert [entry["short_description"] for entry in caption["images"]] == ["left image", "right image"]
    assert [entry["path"] for entry in caption["images"]] == [str(first), str(second)]


class _PlainInterface:
    """Minimal non-Telegram interface for prompt-shape assertions."""

    storage_id = 1
    thread_id = 0
    user_data = "IDE user"
    uploaded_attachments: list[AttachmentMeta] | None = None


@pytest.fixture
def fake_user() -> SimpleNamespace:
    """Provide a user with a recording LLM provider.

    Returns:
        A namespace mimicking the user object used by the prompt builder.
    """
    provider = AsyncMock()
    provider.get_chat_response.return_value = (
        ChatResponseSchema(answer="ok", provider="test-provider", model="test-model", usage=UsageSchema()),
        [],
    )
    return SimpleNamespace(
        stt_provider=None,
        get_active_llm_provider=lambda thread_id: provider,
        get_active_llm_model=lambda thread_id: "test-model",
        provider=provider,
    )


async def _last_prompt(db: Any, fake_user: SimpleNamespace, **kwargs: Any) -> dict[str, Any]:
    """Run a turn through the real prompt builder and return the built prompt.

    Args:
        db: The mocked database.
        fake_user: The recording user fixture.
        **kwargs: Extra keyword arguments for ``get_llm_chat_completion_answer``.

    Returns:
        The parsed JSON prompt the provider received as the last message.
    """
    await get_llm_chat_completion_answer.__wrapped__(db, 1, **kwargs)
    message = fake_user.provider.get_chat_response.await_args.kwargs["messages"][-1]
    return json.loads(message.content)


@pytest.mark.asyncio
async def test_caption_turn_coexists_with_structured_attachments(fake_user: SimpleNamespace) -> None:
    """The caption payload and the structured attachments block share one role="user" message.

    The caption JSON is staged by the vision path and becomes the turn's
    prompt payload, sent as a plain-text ``role="user"`` message exactly like
    the Telegram caption turn; the structured ``attachments`` block from the
    upload receipt is added on top of it.
    """
    db = AsyncMock()
    db.get_or_create_user.return_value = fake_user
    db.get_conversation_messages.return_value = []

    interface = _PlainInterface()
    interface.uploaded_attachments = [make_image_meta("/data/uploads/7/img.png")]
    caption = json.dumps({"user_caption": "what is this?", "images": []})

    prompt = await _last_prompt(
        db, fake_user, user_text_message="what is this?", user_caption=caption, interface=interface
    )

    assert prompt["type"] == "system message"
    assert prompt["caption"] == caption
    assert prompt["attachments"] == [
        {
            "path": "/data/uploads/7/img.png",
            "filename": "img.png",
            "mime_type": "image/png",
            "size": 9,
            "kind": "image",
        }
    ]


def test_prompt_attachments_skip_non_list_uploads() -> None:
    """Duck-typed interfaces without upload lists keep the prompt untouched."""
    prompt: dict[str, Any] = {"type": "system message", "caption": "{}"}
    apply_prompt_attachments(prompt=prompt, interface=cast(Any, SimpleNamespace(uploaded_attachments="nope")))
    assert "attachments" not in prompt


def test_uploads_root_constant_unchanged() -> None:
    """The media reference caps stay untouched by the vision path."""
    assert bot_module.MAX_REFERENCE_IMAGE_BYTES == 10 * 1024 * 1024
    assert attachment_storage.MAX_IMAGE_ATTACHMENT_BYTES == 20 * 1024 * 1024


@pytest.mark.asyncio
async def test_attachment_only_turn_builds_file_upload_prompt(fake_user: SimpleNamespace) -> None:
    """An empty-prompt attachment turn (no vision caption) still builds a valid prompt.

    A desktop request with attachments but no text and no staged caption
    (non-image or undescribed uploads) must not hit the "No prompt data
    provided" guard: the structured attachments block carries the turn.
    """
    db = AsyncMock()
    db.get_or_create_user.return_value = fake_user
    db.get_conversation_messages.return_value = []

    interface = _PlainInterface()
    interface.uploaded_attachments = [make_file_meta("/data/uploads/9/report.pdf")]

    prompt = await _last_prompt(db, fake_user, user_text_message="", interface=interface)

    assert prompt["type"] == "system message"
    assert json.loads(prompt["caption"]) == {"user_caption": "no data", "images": []}
    assert prompt["attachments"] == [
        {
            "path": "/data/uploads/9/report.pdf",
            "filename": "report.pdf",
            "mime_type": "application/pdf",
            "size": 13,
            "kind": "file",
        }
    ]


@pytest.mark.asyncio
async def test_turn_without_any_prompt_data_still_raises(fake_user: SimpleNamespace) -> None:
    """A turn with no text, no caption and no uploads keeps the ValueError guard."""
    db = AsyncMock()
    db.get_or_create_user.return_value = fake_user
    db.get_conversation_messages.return_value = []

    interface = _PlainInterface()

    with pytest.raises(ValueError, match="No prompt data provided"):
        await get_llm_chat_completion_answer.__wrapped__(db, 1, user_text_message="", interface=interface)  # type: ignore[arg-type]
