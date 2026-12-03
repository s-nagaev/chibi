"""Tests for per-call quality/resolution/aspect handling in the OpenAI image paths."""

from collections.abc import Iterator
from io import BytesIO
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest
from loguru import logger

from chibi.config import gpt_settings
from chibi.services.providers.image_capabilities import ImageGenParams, get_capability
from chibi.services.providers.openai import OpenAI

TEST_TOKEN = "test-token-for-image-params"


@pytest.fixture(scope="function")
def openai_client() -> Iterator[SimpleNamespace]:
    """Patch the AsyncOpenAI client factory and return the fake client namespace.

    The fake is a SimpleNamespace (not callable) so the provider's
    ``__getattribute__`` wrapper leaves it untouched; ``images.edit`` and
    ``images.generate`` are AsyncMocks configured per test.
    """
    images = SimpleNamespace(edit=AsyncMock(), generate=AsyncMock())
    fake_client = SimpleNamespace(images=images)
    with patch("chibi.services.providers.provider.AsyncOpenAI", return_value=fake_client):
        yield fake_client


@pytest.fixture()
def log_records() -> Iterator[list[str]]:
    """Capture loguru warning records for the duration of a test."""
    records: list[str] = []
    handler_id = logger.add(records.append, level="WARNING")
    yield records
    logger.remove(handler_id)


def _make_generate_response() -> SimpleNamespace:
    """Build a fake images.generate response with a single URL image."""
    image = SimpleNamespace(url="https://example.com/generated.png", b64_json=None)
    return SimpleNamespace(data=[image])


def _make_edit_response() -> SimpleNamespace:
    """Build a fake images.edit response with base64 image data."""
    import base64

    image = SimpleNamespace(b64_json=base64.b64encode(b"edited-bytes").decode())
    return SimpleNamespace(data=[image])


@pytest.mark.asyncio
async def test_generation_with_params_passes_resolved_size_and_quality(
    openai_client: SimpleNamespace,
) -> None:
    """Per-call quality and tier+aspect resolve into the concrete API parameters."""
    provider = OpenAI(token=TEST_TOKEN)
    openai_client.images.generate = AsyncMock(return_value=_make_generate_response())
    params = ImageGenParams(quality="high", resolution="2K", aspect="16:9")

    await provider.get_images(prompt="a cat", model="gpt-image-2.5-sunburst", image_params=params)

    kwargs = openai_client.images.generate.await_args.kwargs
    assert kwargs["model"] == "gpt-image-2.5-sunburst"
    assert kwargs["quality"] == "high"
    assert kwargs["size"] == "2048x1152"


@pytest.mark.asyncio
async def test_generation_tier_and_portrait_aspect_map_to_expected_wxh(
    openai_client: SimpleNamespace,
) -> None:
    """The 2K tier with a 9:16 aspect resolves to a portrait WxH pair."""
    provider = OpenAI(token=TEST_TOKEN)
    openai_client.images.generate = AsyncMock(return_value=_make_generate_response())
    params = ImageGenParams(resolution="2K", aspect="9:16")

    await provider.get_images(prompt="a cat", model="gpt-image-2", image_params=params)

    kwargs = openai_client.images.generate.await_args.kwargs
    width, height = (int(side) for side in kwargs["size"].split("x"))
    assert width < height
    assert width * height <= 8_294_400
    assert width % 16 == 0
    assert height % 16 == 0


@pytest.mark.asyncio
async def test_generation_explicit_resolution_string_passes_through(
    openai_client: SimpleNamespace,
) -> None:
    """An explicit WIDTHxHEIGHT resolution is sent as-is when it fits the constraints."""
    provider = OpenAI(token=TEST_TOKEN)
    openai_client.images.generate = AsyncMock(return_value=_make_generate_response())
    params = ImageGenParams(quality="low", resolution="2560x1440")

    await provider.get_images(prompt="a cat", model="gpt-image-2", image_params=params)

    kwargs = openai_client.images.generate.await_args.kwargs
    assert kwargs["size"] == "2560x1440"
    assert kwargs["quality"] == "low"


@pytest.mark.asyncio
async def test_generation_oversized_explicit_resolution_is_fitted(
    openai_client: SimpleNamespace,
    log_records: list[Any],
) -> None:
    """An explicit size above the pixel window is scaled down, never sent as-is."""
    provider = OpenAI(token=TEST_TOKEN)
    openai_client.images.generate = AsyncMock(return_value=_make_generate_response())
    params = ImageGenParams(resolution="8000x8000")

    await provider.get_images(prompt="a cat", model="gpt-image-2", image_params=params)

    kwargs = openai_client.images.generate.await_args.kwargs
    width, height = (int(side) for side in kwargs["size"].split("x"))
    assert width * height <= 8_294_400
    assert width % 16 == 0 and height % 16 == 0
    assert any("fitted" in record for record in log_records)


@pytest.mark.asyncio
async def test_generation_xhigh_on_gpt_image_2_degrades_to_high(
    openai_client: SimpleNamespace,
    log_records: list[Any],
) -> None:
    """A quality level above the model ceiling degrades along the chain."""
    provider = OpenAI(token=TEST_TOKEN)
    openai_client.images.generate = AsyncMock(return_value=_make_generate_response())
    params = ImageGenParams(quality="max")

    await provider.get_images(prompt="a cat", model="gpt-image-2", image_params=params)

    kwargs = openai_client.images.generate.await_args.kwargs
    assert kwargs["quality"] == "high"
    assert any("downgraded" in record for record in log_records)


@pytest.mark.asyncio
async def test_generation_xhigh_on_gpt_image_2_5_passes_through(
    openai_client: SimpleNamespace,
) -> None:
    """xhigh/max are native levels for the gpt-image-2.5/2.6 family."""
    provider = OpenAI(token=TEST_TOKEN)
    openai_client.images.generate = AsyncMock(return_value=_make_generate_response())
    params = ImageGenParams(quality="xhigh")

    await provider.get_images(prompt="a cat", model="gpt-image-2.6-flare", image_params=params)

    kwargs = openai_client.images.generate.await_args.kwargs
    assert kwargs["quality"] == "xhigh"


@pytest.mark.asyncio
async def test_generation_none_params_keep_global_behavior(
    openai_client: SimpleNamespace,
    log_records: list[Any],
) -> None:
    """All-None per-call params reproduce the global quality/size without warnings."""
    provider = OpenAI(token=TEST_TOKEN)
    openai_client.images.generate = AsyncMock(return_value=_make_generate_response())

    await provider.get_images(prompt="a cat", model="gpt-image-2", image_params=ImageGenParams())

    kwargs = openai_client.images.generate.await_args.kwargs
    assert kwargs["quality"] == gpt_settings.image_quality
    assert kwargs["size"] == gpt_settings.image_size_openai
    assert not log_records


@pytest.mark.asyncio
async def test_generation_without_params_keeps_global_behavior(
    openai_client: SimpleNamespace,
) -> None:
    """image_params=None keeps the historical global-settings call shape."""
    provider = OpenAI(token=TEST_TOKEN)
    openai_client.images.generate = AsyncMock(return_value=_make_generate_response())

    await provider.get_images(prompt="a cat", model="dall-e-3", image_params=None)

    kwargs = openai_client.images.generate.await_args.kwargs
    assert kwargs["quality"] == provider.image_quality
    assert kwargs["size"] == provider.image_size


@pytest.mark.asyncio
async def test_unknown_model_falls_back_to_globals_with_warning(
    openai_client: SimpleNamespace,
    log_records: list[Any],
) -> None:
    """A model outside the registry ignores per-call params and logs a warning."""
    provider = OpenAI(token=TEST_TOKEN)
    openai_client.images.generate = AsyncMock(return_value=_make_generate_response())
    params = ImageGenParams(quality="high", resolution="4K", aspect="1:1")

    await provider.get_images(prompt="a cat", model="dall-e-3", image_params=params)

    kwargs = openai_client.images.generate.await_args.kwargs
    assert kwargs["quality"] == provider.image_quality
    assert kwargs["size"] == provider.image_size
    assert any("Unknown provider/model" in record for record in log_records)


@pytest.mark.asyncio
async def test_invalid_resolution_degrades_to_global_size(
    openai_client: SimpleNamespace,
    log_records: list[Any],
) -> None:
    """An unparseable per-call resolution falls back to the global size."""
    provider = OpenAI(token=TEST_TOKEN)
    openai_client.images.generate = AsyncMock(return_value=_make_generate_response())
    params = ImageGenParams(resolution="banana")

    await provider.get_images(prompt="a cat", model="gpt-image-2", image_params=params)

    kwargs = openai_client.images.generate.await_args.kwargs
    assert kwargs["size"] == gpt_settings.image_size_openai
    assert any("Invalid per-call resolution" in record for record in log_records)


@pytest.mark.asyncio
async def test_edit_path_with_params_respects_quality_and_size(
    openai_client: SimpleNamespace,
) -> None:
    """The image-to-image edit path honors the resolved quality and size."""
    provider = OpenAI(token=TEST_TOKEN)
    openai_client.images.edit = AsyncMock(return_value=_make_edit_response())
    params = ImageGenParams(quality="high", resolution="2K", aspect="9:16")

    await provider.get_images(
        prompt="make it red", model="gpt-image-2", images=[(b"ref", "image/png")], image_params=params
    )

    kwargs = openai_client.images.edit.await_args.kwargs
    assert kwargs["quality"] == "high"
    width, height = (int(side) for side in kwargs["size"].split("x"))
    assert width < height
    assert width % 16 == 0 and height % 16 == 0


@pytest.mark.asyncio
async def test_edit_path_none_params_omit_quality(
    openai_client: SimpleNamespace,
) -> None:
    """Without per-call params the edit call sends only the global size, no quality."""
    from openai import omit

    provider = OpenAI(token=TEST_TOKEN)
    openai_client.images.edit = AsyncMock(return_value=_make_edit_response())

    await provider.get_images(prompt="make it red", model="gpt-image-2", images=[(b"ref", "image/png")])

    kwargs = openai_client.images.edit.await_args.kwargs
    assert kwargs["quality"] is omit
    assert kwargs["size"] == provider.image_size


@pytest.mark.asyncio
async def test_edit_path_unknown_model_falls_back_to_globals(
    openai_client: SimpleNamespace,
) -> None:
    """The edit path degrades to the global values for a model outside the registry.

    ``gpt-image-1.5`` is a real upstream model the registry does not cover yet,
    so it passes the image-input gate while exercising the fallback.
    """
    provider = OpenAI(token=TEST_TOKEN)
    openai_client.images.edit = AsyncMock(return_value=_make_edit_response())
    params = ImageGenParams(quality="high", resolution="2K")

    await provider.get_images(
        prompt="make it red", model="gpt-image-1.5", images=[(b"ref", "image/png")], image_params=params
    )

    kwargs = openai_client.images.edit.await_args.kwargs
    assert kwargs["quality"] == provider.image_quality
    assert kwargs["size"] == provider.image_size


@pytest.mark.asyncio
async def test_edit_result_returns_decoded_bytes(openai_client: SimpleNamespace) -> None:
    """The edit path still returns BytesIO payloads for per-call-param requests."""
    provider = OpenAI(token=TEST_TOKEN)
    openai_client.images.edit = AsyncMock(return_value=_make_edit_response())
    params = ImageGenParams(quality="high", resolution="2K", aspect="9:16")

    result = await provider.get_images(
        prompt="make it red", model="gpt-image-2", images=[(b"ref", "image/png")], image_params=params
    )

    assert isinstance(result[0], BytesIO)
    assert result[0].getvalue() == b"edited-bytes"


def test_registry_matches_dated_gpt_image_2_snapshot() -> None:
    """The dated gpt-image-2 snapshot resolves to the base model's capabilities."""
    capability = get_capability("OpenAI", "gpt-image-2-2026-04-21")
    assert capability is not None
    assert capability.family == "gpt-image-2"
    from chibi.services.providers.image_capabilities import QualityLevel

    assert QualityLevel.XHIGH not in capability.quality_levels
    assert QualityLevel.MAX not in capability.quality_levels


def test_registry_gpt_image_2_5_supports_xhigh_and_max() -> None:
    """The gpt-image-2.5/2.6 family exposes the full quality ladder."""
    from chibi.services.providers.image_capabilities import QualityLevel

    capability = get_capability("OpenAI", "gpt-image-2.5-sunburst")
    assert capability is not None
    assert QualityLevel.XHIGH in capability.quality_levels
    assert QualityLevel.MAX in capability.quality_levels
    assert capability.max_side == 3840
    assert capability.side_multiple == 16
    assert capability.min_pixels == 655_360
    assert capability.max_pixels == 8_294_400
