"""Tests for per-call quality/resolution/aspect handling in the misc image providers."""

from collections.abc import Iterator
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest
from loguru import logger
from openai import omit

from chibi.config import gpt_settings
from chibi.services.image_capabilities import ImageGenParams
from chibi.services.providers.alibaba import Alibaba
from chibi.services.providers.grok import Grok
from chibi.services.providers.minimax import Minimax
from chibi.services.providers.zhipuai import ZhipuAI

TEST_TOKEN = "test-token-for-image-params"


@pytest.fixture()
def log_records() -> Iterator[list[Any]]:
    """Capture loguru warning records for the duration of a test."""
    records: list[Any] = []
    handler_id = logger.add(records.append, level="WARNING")
    yield records
    logger.remove(handler_id)


def _warnings_text(records: list[Any]) -> str:
    return " ".join(str(record) for record in records)


# ---------------------------------------------------------------------------
# Alibaba (DashScope AioImageGeneration)
# ---------------------------------------------------------------------------


def _make_alibaba_response() -> SimpleNamespace:
    choice = SimpleNamespace(message=SimpleNamespace(content=[{"image": "https://example.com/alibaba.png"}]))
    return SimpleNamespace(status_code=200, output=SimpleNamespace(choices=[choice]))


@pytest.fixture()
def alibaba_call() -> Iterator[AsyncMock]:
    """Patch the DashScope AioImageGeneration entry point."""
    with patch("chibi.services.providers.alibaba.AioImageGeneration") as aio:
        call = AsyncMock(return_value=_make_alibaba_response())
        aio.call = call
        yield call


def _alibaba_size(call: AsyncMock) -> str:
    assert call.await_args is not None
    return call.await_args.kwargs["size"]


@pytest.mark.asyncio
async def test_alibaba_none_params_keep_global_behavior(alibaba_call: AsyncMock) -> None:
    """Without per-call params the request is byte-identical to the historical one."""
    provider = Alibaba(token=TEST_TOKEN)

    await provider.get_images(prompt="a cat", model="qwen-image-plus", image_params=None)

    assert alibaba_call.await_args is not None
    kwargs = alibaba_call.await_args.kwargs
    assert _alibaba_size(alibaba_call) == gpt_settings.image_size_alibaba
    assert kwargs["prompt_extend"] is True
    assert kwargs["watermark"] is False


@pytest.mark.asyncio
async def test_alibaba_tier_and_aspect_resolve_into_size(alibaba_call: AsyncMock) -> None:
    """A per-call tier combined with the aspect ratio becomes a W*H size string."""
    provider = Alibaba(token=TEST_TOKEN)
    params = ImageGenParams(resolution="2K", aspect="16:9")

    await provider.get_images(prompt="a cat", model="qwen-image-plus", image_params=params)

    assert _alibaba_size(alibaba_call) == "2048*1152"


@pytest.mark.asyncio
async def test_alibaba_explicit_size_passthrough(alibaba_call: AsyncMock) -> None:
    """An explicit WxH per-call resolution passes through unchanged."""
    provider = Alibaba(token=TEST_TOKEN)
    params = ImageGenParams(resolution="1024x1024")

    await provider.get_images(prompt="a cat", model="qwen-image-plus", image_params=params)

    assert _alibaba_size(alibaba_call) == "1024*1024"


@pytest.mark.asyncio
async def test_alibaba_quality_ignored_with_warning(alibaba_call: AsyncMock, log_records: list[Any]) -> None:
    """Alibaba has no quality parameter: an explicit quality is dropped with a warning."""
    provider = Alibaba(token=TEST_TOKEN)
    params = ImageGenParams(quality="high")

    await provider.get_images(prompt="a cat", model="qwen-image-plus", image_params=params)

    assert _alibaba_size(alibaba_call) == gpt_settings.image_size_alibaba
    assert "quality" in _warnings_text(log_records).lower()


@pytest.mark.asyncio
async def test_alibaba_unknown_model_falls_back_to_global(alibaba_call: AsyncMock, log_records: list[Any]) -> None:
    """An unregistered model keeps the global size and logs the unknown-model warning."""
    provider = Alibaba(token=TEST_TOKEN)
    params = ImageGenParams(resolution="2K")

    await provider.get_images(prompt="a cat", model="z-image-turbo", image_params=params)

    assert _alibaba_size(alibaba_call) == gpt_settings.image_size_alibaba
    assert "Unknown provider/model" in _warnings_text(log_records)


# ---------------------------------------------------------------------------
# Grok (OpenAI-compatible Images API + xAI extra_body)
# ---------------------------------------------------------------------------


def _make_generate_response() -> SimpleNamespace:
    image = SimpleNamespace(url="https://example.com/grok.png", b64_json=None)
    return SimpleNamespace(data=[image])


@pytest.fixture(scope="function")
def grok_client() -> Iterator[SimpleNamespace]:
    """Patch the AsyncOpenAI client factory and return the fake client namespace."""
    images = SimpleNamespace(generate=AsyncMock(return_value=_make_generate_response()))
    fake_client = SimpleNamespace(images=images)
    with patch("chibi.services.providers.provider.AsyncOpenAI", return_value=fake_client):
        yield fake_client


def _grok_kwargs(grok_client: SimpleNamespace) -> dict[str, Any]:
    return grok_client.images.generate.await_args.kwargs


@pytest.mark.asyncio
async def test_grok_none_params_keep_global_behavior(grok_client: SimpleNamespace) -> None:
    """Without per-call params the request matches the historical hardcoded shape."""
    provider = Grok(token=TEST_TOKEN)

    await provider.get_images(prompt="a cat", model="grok-imagine-image-quality", image_params=None)

    kwargs = _grok_kwargs(grok_client)
    assert kwargs["quality"] is omit
    assert kwargs["size"] is None
    assert kwargs["extra_body"] == {"aspect_ratio": "16:9"}


@pytest.mark.asyncio
async def test_grok_quality_sent_on_2_0(grok_client: SimpleNamespace) -> None:
    """A per-call quality on grok-imagine-image-2.0 is sent as the quality param."""
    provider = Grok(token=TEST_TOKEN)
    params = ImageGenParams(quality="low")

    await provider.get_images(prompt="a cat", model="grok-imagine-image-2.0", image_params=params)

    assert _grok_kwargs(grok_client)["quality"] == "low"


@pytest.mark.asyncio
async def test_grok_quality_downgraded_on_2_0(grok_client: SimpleNamespace, log_records: list[Any]) -> None:
    """`high` degrades to `medium` on the 2.0 family with a warning."""
    provider = Grok(token=TEST_TOKEN)
    params = ImageGenParams(quality="high")

    await provider.get_images(prompt="a cat", model="grok-imagine-image-2.0", image_params=params)

    assert _grok_kwargs(grok_client)["quality"] == "medium"
    assert "downgraded" in _warnings_text(log_records)


@pytest.mark.asyncio
async def test_grok_quality_omitted_on_non_2_0(grok_client: SimpleNamespace, log_records: list[Any]) -> None:
    """The pre-2.0 family has no quality support: the parameter stays omitted."""
    provider = Grok(token=TEST_TOKEN)
    params = ImageGenParams(quality="high")

    await provider.get_images(prompt="a cat", model="grok-imagine-image-quality", image_params=params)

    assert _grok_kwargs(grok_client)["quality"] is omit
    assert "quality" in _warnings_text(log_records).lower()


@pytest.mark.asyncio
async def test_grok_resolution_tier_sent_lowercase(grok_client: SimpleNamespace) -> None:
    """A per-call resolution tier travels via extra_body in the API's lowercase form."""
    provider = Grok(token=TEST_TOKEN)
    params = ImageGenParams(resolution="2K")

    await provider.get_images(prompt="a cat", model="grok-imagine-image-2.0", image_params=params)

    extra_body = _grok_kwargs(grok_client)["extra_body"]
    assert extra_body == {"aspect_ratio": "16:9", "resolution": "2k"}


@pytest.mark.asyncio
async def test_grok_resolution_downgraded(grok_client: SimpleNamespace, log_records: list[Any]) -> None:
    """The removed 1.5K tier degrades to 1k with a warning."""
    provider = Grok(token=TEST_TOKEN)
    params = ImageGenParams(resolution="1.5K")

    await provider.get_images(prompt="a cat", model="grok-imagine-image-quality", image_params=params)

    assert _grok_kwargs(grok_client)["extra_body"]["resolution"] == "1k"
    assert "1.5K" in _warnings_text(log_records)


@pytest.mark.asyncio
async def test_grok_resolution_omitted_when_not_requested(grok_client: SimpleNamespace) -> None:
    """An aspect-only per-call override must not introduce a resolution parameter."""
    provider = Grok(token=TEST_TOKEN)
    params = ImageGenParams(aspect="9:16")

    await provider.get_images(prompt="a cat", model="grok-imagine-image-2.0", image_params=params)

    extra_body = _grok_kwargs(grok_client)["extra_body"]
    assert extra_body == {"aspect_ratio": "9:16"}
    assert "resolution" not in extra_body
    assert _grok_kwargs(grok_client)["quality"] is omit


@pytest.mark.asyncio
async def test_grok_aspect_closest_supported(grok_client: SimpleNamespace, log_records: list[Any]) -> None:
    """An unsupported aspect degrades to the closest value from the live enum."""
    provider = Grok(token=TEST_TOKEN)
    params = ImageGenParams(aspect="5:4")

    await provider.get_images(prompt="a cat", model="grok-imagine-image-quality", image_params=params)

    assert _grok_kwargs(grok_client)["extra_body"]["aspect_ratio"] == "4:3"
    assert "closest" in _warnings_text(log_records)


# ---------------------------------------------------------------------------
# ZhipuAI (raw HTTP image generation)
# ---------------------------------------------------------------------------


def _make_rest_response(payload: dict[str, Any]) -> SimpleNamespace:
    return SimpleNamespace(json=lambda: payload)


@pytest.fixture()
def zhipu_request() -> Iterator[AsyncMock]:
    """Patch the shared RestApiFriendlyProvider HTTP entry point for ZhipuAI."""
    provider_patch = patch.object(ZhipuAI, "_request", new_callable=AsyncMock)
    with provider_patch as request:
        request.return_value = _make_rest_response({"data": [{"url": "https://example.com/zhipu.png"}]})
        yield request


def _zhipu_data(request: AsyncMock) -> dict[str, Any]:
    assert request.await_args is not None
    return request.await_args.kwargs["data"]


@pytest.mark.asyncio
async def test_zhipu_none_params_use_registry_default(zhipu_request: AsyncMock) -> None:
    """Without per-call params the documented default size and quality are sent."""
    provider = ZhipuAI(token=TEST_TOKEN)

    await provider.get_images(prompt="a cat", model="glm-image", image_params=None)

    data = _zhipu_data(zhipu_request)
    assert data["size"] == "1280x1280"
    assert data["quality"] == "hd"


@pytest.mark.asyncio
async def test_zhipu_explicit_size_sent(zhipu_request: AsyncMock) -> None:
    """An explicit WxH within the documented window replaces the default size."""
    provider = ZhipuAI(token=TEST_TOKEN)
    params = ImageGenParams(resolution="1024x1024")

    await provider.get_images(prompt="a cat", model="glm-image", image_params=params)

    data = _zhipu_data(zhipu_request)
    assert data["size"] == "1024x1024"
    assert data["quality"] == "hd"


@pytest.mark.asyncio
async def test_zhipu_explicit_size_fitted_into_window(zhipu_request: AsyncMock, log_records: list[Any]) -> None:
    """An oversized WxH is scaled into the documented window with a warning."""
    provider = ZhipuAI(token=TEST_TOKEN)
    params = ImageGenParams(resolution="4000x4000")

    await provider.get_images(prompt="a cat", model="glm-image", image_params=params)

    size = _zhipu_data(zhipu_request)["size"]
    width, height = (int(side) for side in size.split("x"))
    assert width <= 2048 and height <= 2048
    assert width % 32 == 0 and height % 32 == 0
    assert width * height <= 4_194_304
    assert "fitted" in _warnings_text(log_records)


@pytest.mark.asyncio
async def test_zhipu_tier_ignored_with_warning(zhipu_request: AsyncMock, log_records: list[Any]) -> None:
    """Resolution tiers are not supported by the Zhipu image API: they are dropped."""
    provider = ZhipuAI(token=TEST_TOKEN)
    params = ImageGenParams(resolution="2K")

    await provider.get_images(prompt="a cat", model="glm-image", image_params=params)

    assert _zhipu_data(zhipu_request)["size"] == "1280x1280"
    assert "2K" in _warnings_text(log_records)


@pytest.mark.asyncio
async def test_zhipu_unknown_model_falls_back(zhipu_request: AsyncMock, log_records: list[Any]) -> None:
    """An unregistered model keeps the default size, sends no quality and logs the warning."""
    provider = ZhipuAI(token=TEST_TOKEN)
    params = ImageGenParams(resolution="1024x1024")

    await provider.get_images(prompt="a cat", model="zhipu-mystery-model", image_params=params)

    data = _zhipu_data(zhipu_request)
    assert data["size"] == "1024x1024"
    assert "quality" not in data
    assert "Unknown provider/model" in _warnings_text(log_records)


# ---------------------------------------------------------------------------
# MiniMax (raw HTTP image generation)
# ---------------------------------------------------------------------------


@pytest.fixture()
def minimax_request() -> Iterator[AsyncMock]:
    """Patch the shared RestApiFriendlyProvider HTTP entry point for Minimax."""
    provider_patch = patch.object(Minimax, "_request", new_callable=AsyncMock)
    with (
        provider_patch as request,
        patch(
            "chibi.services.providers.minimax.download_media",
            new_callable=AsyncMock,
            return_value=b"image-bytes",
        ),
    ):
        request.return_value = _make_rest_response({"data": {"image_urls": ["https://example.com/mm.png"]}})
        yield request


def _minimax_data(request: AsyncMock) -> dict[str, Any]:
    assert request.await_args is not None
    return request.await_args.kwargs["data"]


@pytest.mark.asyncio
async def test_minimax_none_params_keep_global_aspect(minimax_request: AsyncMock) -> None:
    """Without per-call params the historical global aspect ratio is sent."""
    provider = Minimax(token=TEST_TOKEN)

    await provider.get_images(prompt="a cat", model="image-01", image_params=None)

    assert _minimax_data(minimax_request)["aspect_ratio"] == gpt_settings.image_aspect_ratio


@pytest.mark.asyncio
async def test_minimax_per_call_aspect_sent(minimax_request: AsyncMock) -> None:
    """A supported per-call aspect replaces the global one."""
    provider = Minimax(token=TEST_TOKEN)
    params = ImageGenParams(aspect="21:9")

    await provider.get_images(prompt="a cat", model="image-01", image_params=params)

    assert _minimax_data(minimax_request)["aspect_ratio"] == "21:9"


@pytest.mark.asyncio
async def test_minimax_unsupported_aspect_closest(minimax_request: AsyncMock, log_records: list[Any]) -> None:
    """An unsupported aspect degrades to the closest enum value with a warning."""
    provider = Minimax(token=TEST_TOKEN)
    params = ImageGenParams(aspect="5:4")

    await provider.get_images(prompt="a cat", model="image-01", image_params=params)

    assert _minimax_data(minimax_request)["aspect_ratio"] == "4:3"
    assert "closest" in _warnings_text(log_records)


@pytest.mark.asyncio
async def test_minimax_explicit_size_sent_without_aspect(minimax_request: AsyncMock, log_records: list[Any]) -> None:
    """An explicit WxH is sent as width/height and aspect_ratio is omitted."""
    provider = Minimax(token=TEST_TOKEN)
    params = ImageGenParams(resolution="1024x768", aspect="21:9")

    await provider.get_images(prompt="a cat", model="image-01", image_params=params)

    data = _minimax_data(minimax_request)
    assert data["width"] == 1024
    assert data["height"] == 768
    assert "aspect_ratio" not in data
    assert "ignored" in _warnings_text(log_records)


@pytest.mark.asyncio
async def test_minimax_default_model_fallback(minimax_request: AsyncMock) -> None:
    """A None model falls back to the provider default instead of serializing null."""
    provider = Minimax(token=TEST_TOKEN)

    await provider.get_images(prompt="a cat", model=None)

    assert _minimax_data(minimax_request)["model"] == "image-01"


@pytest.mark.asyncio
async def test_minimax_quality_and_resolution_tier_ignored(minimax_request: AsyncMock, log_records: list[Any]) -> None:
    """Quality and resolution tiers are not supported by image-01: dropped with warnings."""
    provider = Minimax(token=TEST_TOKEN)
    params = ImageGenParams(quality="high", resolution="2K")

    await provider.get_images(prompt="a cat", model="image-01", image_params=params)

    data = _minimax_data(minimax_request)
    assert data["aspect_ratio"] == gpt_settings.image_aspect_ratio
    assert "width" not in data and "height" not in data
    assert len(log_records) == 2


@pytest.mark.asyncio
async def test_minimax_unknown_model_falls_back(minimax_request: AsyncMock, log_records: list[Any]) -> None:
    """An unregistered model keeps the global aspect and logs the unknown-model warning."""
    provider = Minimax(token=TEST_TOKEN)
    params = ImageGenParams(aspect="21:9")

    await provider.get_images(prompt="a cat", model="image-99", image_params=params)

    assert _minimax_data(minimax_request)["aspect_ratio"] == gpt_settings.image_aspect_ratio
    assert "Unknown provider/model" in _warnings_text(log_records)
