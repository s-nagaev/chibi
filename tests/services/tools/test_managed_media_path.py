"""Tests for managed media store path access in generate_image and analyze_image."""

import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import AsyncMock, Mock, patch

import pytest

from chibi.config import application_settings, gpt_settings
from chibi.services.providers.tools import media
from chibi.services.providers.tools.exceptions import ToolException
from chibi.services.providers.tools.media import GenerateImageTool
from chibi.services.providers.tools.utils import is_managed_media_path
from chibi.services.providers.tools.vision import AnalyzeImageTool

STORAGE_ID = 777
THREAD_ID = 42


@pytest.fixture
def media_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Redirect the attachment store into a temp directory and return the media root."""
    monkeypatch.setattr(application_settings, "local_data_path", str(tmp_path))
    return tmp_path / "media"


@pytest.fixture
def session_interface() -> SimpleNamespace:
    """Return a minimal interface bound to a single session identity."""
    return SimpleNamespace(
        user_id=12345,
        storage_id=STORAGE_ID,
        thread_id=THREAD_ID,
        delivers_to_user=True,
        send_images=AsyncMock(),
    )


def _make_media_file(media_root: Path, storage_id: int, thread_id: int, name: str = "generated.png") -> Path:
    """Write a file into the thread's media directory and return its path.

    Args:
        media_root: Root of the media store.
        storage_id: Storage owner identifier.
        thread_id: Thread identifier.
        name: File name to create.

    Returns:
        The absolute path of the written file.
    """
    directory = media_root / str(storage_id) / str(thread_id)
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / name
    target.write_bytes(b"managed-image-bytes")
    return target


class TestIsManagedMediaPath:
    """Tests for the shared managed media path predicate."""

    def test_own_thread_media_file_is_managed(self, media_root: Path, session_interface: SimpleNamespace) -> None:
        """A file in the session's own media directory is accepted."""
        file_path = _make_media_file(media_root, STORAGE_ID, THREAD_ID)

        assert is_managed_media_path(cast(Any, session_interface), str(file_path)) is True

    def test_path_outside_media_store_is_rejected(
        self, media_root: Path, tmp_path: Path, session_interface: SimpleNamespace
    ) -> None:
        """A file outside the media store is not managed media."""
        outside = tmp_path / "photo.png"
        outside.write_bytes(b"bytes")

        assert is_managed_media_path(cast(Any, session_interface), str(outside)) is False

    def test_other_thread_media_file_is_rejected(self, media_root: Path, session_interface: SimpleNamespace) -> None:
        """A file in another thread's media directory is rejected."""
        file_path = _make_media_file(media_root, STORAGE_ID, THREAD_ID + 1)

        assert is_managed_media_path(cast(Any, session_interface), str(file_path)) is False

    def test_other_storage_media_file_is_rejected(self, media_root: Path, session_interface: SimpleNamespace) -> None:
        """A file in another storage owner's media directory is rejected."""
        file_path = _make_media_file(media_root, STORAGE_ID + 1, THREAD_ID)

        assert is_managed_media_path(cast(Any, session_interface), str(file_path)) is False

    def test_media_directory_itself_is_rejected(self, media_root: Path, session_interface: SimpleNamespace) -> None:
        """The thread media directory itself is not a file and is rejected."""
        _make_media_file(media_root, STORAGE_ID, THREAD_ID)
        directory = media_root / str(STORAGE_ID) / str(THREAD_ID)

        assert is_managed_media_path(cast(Any, session_interface), str(directory)) is False

    def test_symlink_escaping_media_store_is_rejected(
        self, media_root: Path, tmp_path: Path, session_interface: SimpleNamespace
    ) -> None:
        """A symlink inside the media store pointing outside it is rejected."""
        secret = tmp_path / "secret.png"
        secret.write_bytes(b"secret")
        directory = media_root / str(STORAGE_ID) / str(THREAD_ID)
        directory.mkdir(parents=True, exist_ok=True)
        link = directory / "escape.png"
        os.symlink(secret, link)

        assert is_managed_media_path(cast(Any, session_interface), str(link)) is False

    def test_traversal_out_of_media_store_is_rejected(
        self, media_root: Path, tmp_path: Path, session_interface: SimpleNamespace
    ) -> None:
        """A traversal path escaping the thread media directory is rejected."""
        outside = tmp_path / "outside.png"
        outside.write_bytes(b"bytes")
        media_file = _make_media_file(media_root, STORAGE_ID, THREAD_ID)
        traversal = str(media_file.parent / ".." / ".." / ".." / "outside.png")

        assert is_managed_media_path(cast(Any, session_interface), traversal) is False
        assert is_managed_media_path(cast(Any, session_interface), str(outside)) is False

    def test_missing_interface_is_rejected(self, media_root: Path) -> None:
        """Without a session identity nothing is managed media."""
        file_path = _make_media_file(media_root, STORAGE_ID, THREAD_ID)

        assert is_managed_media_path(None, str(file_path)) is False


@pytest.fixture
def generate_mock(monkeypatch: pytest.MonkeyPatch) -> AsyncMock:
    """Patch generate_image collaborators and return the generation mock."""
    provider = Mock()
    provider.image_to_image_ready = True
    provider.supports_image_input = Mock(return_value=True)
    user = Mock()
    user.providers.get = Mock(return_value=provider)
    monkeypatch.setattr(media, "user_has_reached_images_generation_limit", AsyncMock(return_value=False))
    monkeypatch.setattr(media, "get_chibi_user", AsyncMock(return_value=user))
    generate = AsyncMock(return_value=[])
    monkeypatch.setattr(media, "generate_image", generate)
    return generate


async def _call_generate(interface: SimpleNamespace, **overrides: object) -> dict[str, Any]:
    """Invoke GenerateImageTool.function with standard arguments plus overrides.

    Args:
        interface: Interface of the current session.
        **overrides: Tool argument overrides.

    Returns:
        The tool result dictionary.
    """
    arguments: dict[str, Any] = {
        "provider": "Gemini",
        "image_model": "gemini-2.5-flash-image",
        "prompt": "a cat",
        "interface": interface,
        "user_id": 12345,
    }
    arguments.update(overrides)
    return await GenerateImageTool.function(**arguments)


@pytest.mark.asyncio
async def test_generate_image_accepts_managed_media_path_without_filesystem_access(
    media_root: Path, session_interface: SimpleNamespace, generate_mock: AsyncMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A managed media path is accepted as a reference while filesystem access is off."""
    monkeypatch.setattr(gpt_settings, "filesystem_access", False)
    file_path = _make_media_file(media_root, STORAGE_ID, THREAD_ID)

    await _call_generate(session_interface, reference_paths=[str(file_path)])

    generate_mock.assert_awaited_once()
    assert generate_mock.await_args is not None
    assert generate_mock.await_args.kwargs["images"] == [(b"managed-image-bytes", "image/png")]


@pytest.mark.asyncio
async def test_generate_image_rejects_arbitrary_path_without_filesystem_access(
    media_root: Path,
    tmp_path: Path,
    session_interface: SimpleNamespace,
    generate_mock: AsyncMock,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An arbitrary local path is still rejected with the existing filesystem error."""
    monkeypatch.setattr(gpt_settings, "filesystem_access", False)
    arbitrary = tmp_path / "arbitrary.png"
    arbitrary.write_bytes(b"bytes")

    with pytest.raises(ToolException, match="Filesystem access is disabled"):
        await _call_generate(session_interface, reference_paths=[str(arbitrary)])


@pytest.mark.asyncio
async def test_generate_image_rejects_other_thread_media_path_without_filesystem_access(
    media_root: Path, session_interface: SimpleNamespace, generate_mock: AsyncMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A media path belonging to another thread is rejected."""
    monkeypatch.setattr(gpt_settings, "filesystem_access", False)
    other_thread = _make_media_file(media_root, STORAGE_ID, THREAD_ID + 1)

    with pytest.raises(ToolException, match="Filesystem access is disabled"):
        await _call_generate(session_interface, reference_paths=[str(other_thread)])


@pytest.mark.asyncio
async def test_generate_image_rejects_symlink_escape_without_filesystem_access(
    media_root: Path,
    tmp_path: Path,
    session_interface: SimpleNamespace,
    generate_mock: AsyncMock,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A symlink in the media store pointing outside is rejected."""
    monkeypatch.setattr(gpt_settings, "filesystem_access", False)
    secret = tmp_path / "secret.png"
    secret.write_bytes(b"secret")
    directory = media_root / str(STORAGE_ID) / str(THREAD_ID)
    directory.mkdir(parents=True, exist_ok=True)
    link = directory / "escape.png"
    os.symlink(secret, link)

    with pytest.raises(ToolException, match="Filesystem access is disabled"):
        await _call_generate(session_interface, reference_paths=[str(link)])


@pytest.mark.asyncio
async def test_analyze_image_accepts_managed_media_path_without_filesystem_access(
    media_root: Path, session_interface: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A managed media path is read and analyzed while filesystem access is off."""
    monkeypatch.setattr(gpt_settings, "filesystem_access", False)
    file_path = _make_media_file(media_root, STORAGE_ID, THREAD_ID)

    with patch("chibi.services.providers.tools.vision.describe_image", new=AsyncMock()) as mock_describe:
        mock_describe.return_value = Mock(model_dump=lambda: {"short_description": "ok"})
        result = await AnalyzeImageTool.function(
            absolute_path=str(file_path), prompt="Describe this", interface=cast(Any, session_interface), user_id=12345
        )

    assert result == {"short_description": "ok"}
    mock_describe.assert_awaited_once()
    call_kwargs = mock_describe.call_args.kwargs
    assert call_kwargs["image"] == b"managed-image-bytes"
    assert call_kwargs["mime_type"] == "image/png"


@pytest.mark.asyncio
async def test_analyze_image_rejects_arbitrary_path_without_filesystem_access(
    media_root: Path, tmp_path: Path, session_interface: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An arbitrary local path is still refused by the filesystem access gate."""
    monkeypatch.setattr(gpt_settings, "filesystem_access", False)
    arbitrary = tmp_path / "arbitrary.png"
    arbitrary.write_bytes(b"bytes")

    with pytest.raises(PermissionError, match="Filesystem access is disabled"):
        await AnalyzeImageTool.function(
            absolute_path=str(arbitrary), prompt="Describe this", interface=cast(Any, session_interface), user_id=12345
        )


@pytest.mark.asyncio
async def test_analyze_image_rejects_other_storage_media_path_without_filesystem_access(
    media_root: Path, session_interface: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A media path belonging to another storage owner is rejected."""
    monkeypatch.setattr(gpt_settings, "filesystem_access", False)
    other_storage = _make_media_file(media_root, STORAGE_ID + 1, THREAD_ID)

    with pytest.raises(PermissionError, match="Filesystem access is disabled"):
        await AnalyzeImageTool.function(
            absolute_path=str(other_storage),
            prompt="Describe this",
            interface=cast(Any, session_interface),
            user_id=12345,
        )


@pytest.mark.asyncio
async def test_analyze_image_rejects_symlink_escape_without_filesystem_access(
    media_root: Path, tmp_path: Path, session_interface: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A symlink in the media store pointing outside is rejected by analyze_image."""
    monkeypatch.setattr(gpt_settings, "filesystem_access", False)
    secret = tmp_path / "secret.png"
    secret.write_bytes(b"secret")
    directory = media_root / str(STORAGE_ID) / str(THREAD_ID)
    directory.mkdir(parents=True, exist_ok=True)
    link = directory / "escape.png"
    os.symlink(secret, link)

    with pytest.raises(PermissionError, match="Filesystem access is disabled"):
        await AnalyzeImageTool.function(
            absolute_path=str(link), prompt="Describe this", interface=cast(Any, session_interface), user_id=12345
        )
