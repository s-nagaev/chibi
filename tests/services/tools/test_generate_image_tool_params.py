"""Tests for the per-call quality/resolution/aspect parameters of the generate_image tool."""

from typing import Any, cast
from unittest.mock import AsyncMock, Mock

import pytest

from chibi.services.image_capabilities import TOOL_ASPECT_OPTIONS, TOOL_QUALITY_OPTIONS
from chibi.services.providers.tools import media
from chibi.services.providers.tools.media import GenerateImageTool

PROVIDER_NAME = "Gemini"
MODEL_NAME = "gemini-3-pro-image"

DEFINITION = cast(dict[str, Any], GenerateImageTool.definition)["function"]
PROPERTIES = cast(dict[str, Any], DEFINITION["parameters"])["properties"]


def test_definition_documents_quality_enum() -> None:
    """The schema exposes the full normalized quality enum."""
    assert PROPERTIES["quality"]["enum"] == list(TOOL_QUALITY_OPTIONS)
    assert "auto" in PROPERTIES["quality"]["enum"]


def test_definition_documents_aspect_enum() -> None:
    """The schema exposes an aspect_ratio enum covering every registry family."""
    assert PROPERTIES["aspect_ratio"]["enum"] == list(TOOL_ASPECT_OPTIONS)
    assert "16:9" in PROPERTIES["aspect_ratio"]["enum"]
    assert "1:1" in PROPERTIES["aspect_ratio"]["enum"]


def test_definition_documents_resolution_string() -> None:
    """The schema accepts a resolution string covering tiers and explicit pixel sizes."""
    assert PROPERTIES["resolution"]["type"] == "string"
    assert "1536x1024" in PROPERTIES["resolution"]["description"]


def test_new_parameters_are_optional() -> None:
    """None of the new per-call parameters is required."""
    required = DEFINITION["parameters"]["required"]
    for name in ("quality", "resolution", "aspect_ratio"):
        assert name not in required


def test_description_no_longer_claims_global_only() -> None:
    """The description drops the 'set globally and cannot be changed' wording."""
    description = DEFINITION["description"]
    assert "cannot be changed" not in description
    assert "global default" in description
    assert "degrade gracefully" in description


def test_description_documents_returned_path_round_trip() -> None:
    """The description teaches the returned path round-trip and the delivered flag."""
    description = DEFINITION["description"]
    assert "analyze_image(absolute_path=...)" in description
    assert "generate_image(reference_paths=[...])" in description
    assert "already delivered" in description
    assert "'images'" in description


def test_reference_paths_description_accepts_returned_path() -> None:
    """The reference_paths parameter description accepts a path returned by generate_image."""
    reference_description = PROPERTIES["reference_paths"]["description"]
    assert "generate_image" in reference_description
    assert "'path'" in reference_description


@pytest.fixture
def mock_interface() -> Mock:
    """Return a mock user interface with a fixed user id."""
    interface = Mock()
    interface.user_id = 12345
    interface.send_images = AsyncMock()
    return interface


@pytest.fixture
def threading_mock(monkeypatch: pytest.MonkeyPatch) -> AsyncMock:
    """Patch the tool collaborators and return the generate_image mock."""
    monkeypatch.setattr(media, "user_has_reached_images_generation_limit", AsyncMock(return_value=False))
    generate = AsyncMock(return_value=[])
    monkeypatch.setattr(media, "generate_image", generate)
    return generate


async def _call(interface: Mock, **overrides: Any) -> dict[str, str]:
    """Invoke GenerateImageTool.function with standard arguments plus overrides.

    Args:
        interface: Mock user interface passed to the tool.
        **overrides: Optional overrides for any tool argument.

    Returns:
        The tool result dictionary.
    """
    arguments: dict[str, Any] = {
        "provider": PROVIDER_NAME,
        "image_model": MODEL_NAME,
        "prompt": "a cat",
        "interface": interface,
        "user_id": 12345,
    }
    arguments.update(overrides)
    return await GenerateImageTool.function(**arguments)


@pytest.mark.asyncio
async def test_per_call_params_reach_generate_image(mock_interface: Mock, threading_mock: AsyncMock) -> None:
    """quality, resolution and aspect_ratio are threaded through to the service layer."""
    result = await _call(mock_interface, quality="high", resolution="2K", aspect_ratio="9:16")

    assert result == {"detail": "Image was successfully generated and sent to user.", "images": []}
    threading_mock.assert_awaited_once_with(
        interface=mock_interface,
        provider_name=PROVIDER_NAME,
        model=MODEL_NAME,
        prompt="a cat",
        images=None,
        quality="high",
        resolution="2K",
        aspect_ratio="9:16",
    )


@pytest.mark.asyncio
async def test_omitted_params_pass_none(mock_interface: Mock, threading_mock: AsyncMock) -> None:
    """A call without per-call parameters forwards None values, keeping global defaults."""
    await _call(mock_interface)

    threading_mock.assert_awaited_once_with(
        interface=mock_interface,
        provider_name=PROVIDER_NAME,
        model=MODEL_NAME,
        prompt="a cat",
        images=None,
        quality=None,
        resolution=None,
        aspect_ratio=None,
    )


@pytest.mark.asyncio
async def test_unknown_enum_values_pass_through_without_crash(
    mock_interface: Mock,
    threading_mock: AsyncMock,
) -> None:
    """Values outside the enums are not rejected at the tool layer: they degrade later."""
    result = await _call(mock_interface, quality="ultra", resolution="9999x9999", aspect_ratio="7:11")

    assert result == {"detail": "Image was successfully generated and sent to user.", "images": []}
    assert threading_mock.await_args is not None
    assert threading_mock.await_args.kwargs["quality"] == "ultra"
    assert threading_mock.await_args.kwargs["resolution"] == "9999x9999"
    assert threading_mock.await_args.kwargs["aspect_ratio"] == "7:11"
