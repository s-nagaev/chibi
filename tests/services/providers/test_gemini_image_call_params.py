"""Tests for per-call quality/resolution/aspect handling in the Gemini image path."""

from collections.abc import Iterator
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest
from loguru import logger

from chibi.config import gpt_settings
from chibi.services.providers.gemini_native import Gemini
from chibi.services.providers.image_capabilities import ImageGenParams

TEST_TOKEN = "test-token-for-image-params"


class _FakeAio:
    """Fake ``Client.aio`` async context manager exposing ``models.generate_content``."""

    def __init__(self, generate_content: AsyncMock) -> None:
        self.models = AsyncMock()
        self.models.generate_content = generate_content

    async def __aenter__(self) -> "_FakeAio":
        return self

    async def __aexit__(self, *exc: object) -> bool:
        return False


@pytest.fixture()
def generate_content_mock() -> Iterator[AsyncMock]:
    """Patch the Gemini client factory and yield the mocked generate_content call."""
    image = AsyncMock()
    image.image_bytes = b"generated-image-bytes"
    part = AsyncMock()
    part.as_image = lambda: image
    response = AsyncMock()
    response.parts = [part]
    mock = AsyncMock(return_value=response)
    fake_client = AsyncMock()
    fake_client.aio = _FakeAio(mock)
    with patch("chibi.services.providers.gemini_native.Client", return_value=fake_client):
        yield mock


@pytest.fixture()
def log_records() -> Iterator[list[Any]]:
    """Capture loguru warning records for the duration of a test."""
    records: list[Any] = []
    handler_id = logger.add(records.append, level="WARNING")
    yield records
    logger.remove(handler_id)


def _call_kwargs(generate_content_mock: AsyncMock) -> dict[str, Any]:
    """Return the kwargs of the mocked generate_content call."""
    await_args = generate_content_mock.await_args
    assert await_args is not None
    return dict(await_args.kwargs)


def _image_config(generate_content_mock: AsyncMock) -> Any:
    """Extract the ImageConfig from the mocked generate_content call."""
    config = _call_kwargs(generate_content_mock)["config"]
    return config.image_config


@pytest.mark.asyncio
async def test_per_call_size_and_aspect_passed_to_api(generate_content_mock: AsyncMock) -> None:
    """Per-call resolution tier and aspect resolve into the ImageConfig fields."""
    provider = Gemini(token=TEST_TOKEN)
    params = ImageGenParams(resolution="4K", aspect="9:16")

    result = await provider.get_images(prompt="a cat", model="models/gemini-3-pro-image", image_params=params)

    image_config = _image_config(generate_content_mock)
    assert image_config.image_size == "4K"
    assert image_config.aspect_ratio == "9:16"
    assert generate_content_mock.await_args is not None
    assert _call_kwargs(generate_content_mock)["model"] == "models/gemini-3-pro-image"
    assert len(result) == 1
    assert result[0].getvalue() == b"generated-image-bytes"


@pytest.mark.asyncio
async def test_params_with_omitted_fields_use_global_defaults(
    generate_content_mock: AsyncMock, log_records: list[Any]
) -> None:
    """All-None per-call fields resolve to the global settings with zero warnings."""
    provider = Gemini(token=TEST_TOKEN)

    await provider.get_images(prompt="a cat", model="models/gemini-3-pro-image", image_params=ImageGenParams())

    image_config = _image_config(generate_content_mock)
    assert image_config.image_size == gpt_settings.image_size_nano_banana
    assert image_config.aspect_ratio == gpt_settings.image_aspect_ratio
    assert log_records == []


@pytest.mark.asyncio
async def test_none_params_keep_global_behavior(generate_content_mock: AsyncMock) -> None:
    """image_params=None reproduces the historical call shape for a Pro model."""
    provider = Gemini(token=TEST_TOKEN)

    await provider.get_images(prompt="a cat", model="models/gemini-3-pro-image", image_params=None)

    image_config = _image_config(generate_content_mock)
    assert image_config.image_size == gpt_settings.image_size_nano_banana
    assert image_config.aspect_ratio == gpt_settings.image_aspect_ratio


@pytest.mark.asyncio
async def test_none_params_keep_legacy_flash_drop(generate_content_mock: AsyncMock) -> None:
    """image_params=None keeps the historical silent size drop for flash-named models."""
    provider = Gemini(token=TEST_TOKEN)

    await provider.get_images(prompt="a cat", model="models/gemini-2.5-flash-image", image_params=None)

    image_config = _image_config(generate_content_mock)
    assert image_config.image_size is None
    assert image_config.aspect_ratio == gpt_settings.image_aspect_ratio


@pytest.mark.asyncio
async def test_4k_downgraded_on_legacy_2_5_model(generate_content_mock: AsyncMock, log_records: list[Any]) -> None:
    """A 4K request on the 1K-only legacy model degrades to 1K with a warning."""
    provider = Gemini(token=TEST_TOKEN)
    params = ImageGenParams(resolution="4K")

    await provider.get_images(prompt="a cat", model="models/gemini-2.5-flash-image", image_params=params)

    image_config = _image_config(generate_content_mock)
    assert image_config.image_size == "1K"
    assert any("downgraded" in str(record) for record in log_records)


@pytest.mark.asyncio
async def test_512px_supported_on_3_1_flash(generate_content_mock: AsyncMock, log_records: list[Any]) -> None:
    """The 512px tier is native to the 3.1 Flash Image model and passes through."""
    provider = Gemini(token=TEST_TOKEN)
    params = ImageGenParams(resolution="512px")

    await provider.get_images(prompt="a cat", model="models/gemini-3.1-flash-image", image_params=params)

    image_config = _image_config(generate_content_mock)
    assert image_config.image_size == "512px"
    assert log_records == []


@pytest.mark.asyncio
async def test_512px_downgraded_on_incapable_model(generate_content_mock: AsyncMock, log_records: list[Any]) -> None:
    """A 512px request on a model without the tier degrades to 1K with a warning."""
    provider = Gemini(token=TEST_TOKEN)
    params = ImageGenParams(resolution="512px")

    await provider.get_images(prompt="a cat", model="models/gemini-nano-banana-2.1", image_params=params)

    image_config = _image_config(generate_content_mock)
    assert image_config.image_size == "1K"
    assert any("downgraded" in str(record) for record in log_records)


@pytest.mark.asyncio
async def test_4k_downgraded_on_3_1_flash_lite(generate_content_mock: AsyncMock, log_records: list[Any]) -> None:
    """A per-call 4K request on the 1K-only 3.1 Flash Lite model degrades to 1K with a warning."""
    provider = Gemini(token=TEST_TOKEN)
    params = ImageGenParams(resolution="4K")

    await provider.get_images(prompt="a cat", model="models/gemini-3.1-flash-lite-image", image_params=params)

    image_config = _image_config(generate_content_mock)
    assert image_config.image_size == "1K"
    assert any("downgraded" in str(record) for record in log_records)


@pytest.mark.asyncio
async def test_omitted_resolution_default_downgraded_on_3_1_flash_lite(
    generate_content_mock: AsyncMock, log_records: list[Any]
) -> None:
    """The global default size (2K) resolves to 1K on the 1K-only Lite model with a warning."""
    provider = Gemini(token=TEST_TOKEN)

    await provider.get_images(prompt="a cat", model="models/gemini-3.1-flash-lite-image", image_params=ImageGenParams())

    image_config = _image_config(generate_content_mock)
    assert image_config.image_size == "1K"
    assert any("downgraded" in str(record) for record in log_records)


@pytest.mark.asyncio
async def test_extreme_aspect_clamped_on_3_pro(generate_content_mock: AsyncMock, log_records: list[Any]) -> None:
    """The 1:4 extreme aspect is not in the 3 Pro enum and falls back to the closest."""
    provider = Gemini(token=TEST_TOKEN)
    params = ImageGenParams(aspect="1:4")

    await provider.get_images(prompt="a cat", model="models/gemini-3-pro-image", image_params=params)

    image_config = _image_config(generate_content_mock)
    assert image_config.aspect_ratio == "9:16"
    assert image_config.image_size == gpt_settings.image_size_nano_banana
    assert any("closest" in str(record) for record in log_records)


@pytest.mark.asyncio
async def test_explicit_quality_ignored_with_warning(generate_content_mock: AsyncMock, log_records: list[Any]) -> None:
    """Gemini has no quality parameter: an explicit request is ignored with a warning."""
    provider = Gemini(token=TEST_TOKEN)
    params = ImageGenParams(quality="high", resolution="2K")

    await provider.get_images(prompt="a cat", model="models/gemini-3-pro-image", image_params=params)

    image_config = _image_config(generate_content_mock)
    assert image_config.image_size == "2K"
    assert any("Quality" in str(record) for record in log_records)


@pytest.mark.asyncio
async def test_omitted_quality_produces_no_warning(generate_content_mock: AsyncMock, log_records: list[Any]) -> None:
    """An omitted quality never triggers the unsupported-quality warning."""
    provider = Gemini(token=TEST_TOKEN)
    params = ImageGenParams(resolution="2K")

    await provider.get_images(prompt="a cat", model="models/gemini-3-pro-image", image_params=params)

    assert log_records == []
    assert _image_config(generate_content_mock).image_size == "2K"


@pytest.mark.asyncio
async def test_unknown_model_falls_back_to_globals_with_warning(
    generate_content_mock: AsyncMock, log_records: list[Any]
) -> None:
    """A model outside the registry keeps the global behavior and logs the unknown warning."""
    provider = Gemini(token=TEST_TOKEN)
    params = ImageGenParams(resolution="2K", aspect="1:1")

    await provider.get_images(prompt="a cat", model="my-custom-image-model", image_params=params)

    image_config = _image_config(generate_content_mock)
    assert image_config.image_size == gpt_settings.image_size_nano_banana
    assert image_config.aspect_ratio == gpt_settings.image_aspect_ratio
    assert any("Unknown provider/model" in str(record) for record in log_records)


@pytest.mark.asyncio
async def test_flash_capable_model_no_longer_silently_drops_size(
    generate_content_mock: AsyncMock, log_records: list[Any]
) -> None:
    """The 3.1 Flash Image model now receives its gated global size instead of a silent drop."""
    provider = Gemini(token=TEST_TOKEN)

    await provider.get_images(prompt="a cat", model="models/gemini-3.1-flash-image", image_params=ImageGenParams())

    image_config = _image_config(generate_content_mock)
    assert image_config.image_size == gpt_settings.image_size_nano_banana
    assert log_records == []
