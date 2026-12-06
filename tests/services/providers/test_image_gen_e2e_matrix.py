"""End-to-end mapping matrix: per-call quality/resolution/aspect from the service layer to provider API payloads.

Each test drives ``chibi.services.user.generate_image`` with per-call parameters,
uses a real provider instance with only its network entry point patched, and
asserts the concrete API payload the provider would send.
"""

from collections.abc import Iterator
from io import BytesIO
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, Mock, patch

import pytest
from loguru import logger

from chibi.config import gpt_settings
from chibi.services.providers.alibaba import Alibaba
from chibi.services.providers.gemini_native import Gemini
from chibi.services.providers.grok import Grok
from chibi.services.providers.minimax import Minimax
from chibi.services.providers.openai import OpenAI
from chibi.services.providers.zhipuai import ZhipuAI
from chibi.services.user import generate_image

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
def log_records() -> Iterator[list[Any]]:
    """Capture loguru warning records for the duration of a test."""
    records: list[Any] = []
    handler_id = logger.add(records.append, level="WARNING")
    yield records
    logger.remove(handler_id)


@pytest.fixture()
def gemini_generate() -> Iterator[AsyncMock]:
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
def openai_client() -> Iterator[SimpleNamespace]:
    """Patch the AsyncOpenAI client factory and return the fake client namespace."""
    images = SimpleNamespace(
        generate=AsyncMock(
            return_value=SimpleNamespace(data=[SimpleNamespace(url="https://example.com/gen.png", b64_json=None)])
        ),
        edit=AsyncMock(return_value=SimpleNamespace(data=[SimpleNamespace(b64_json="ZWRpdGVkLWJ5dGVz")])),
    )
    fake_client = SimpleNamespace(images=images)
    with patch("chibi.services.providers.provider.AsyncOpenAI", return_value=fake_client):
        yield fake_client


@pytest.fixture()
def alibaba_call() -> Iterator[AsyncMock]:
    """Patch the DashScope AioImageGeneration entry point."""
    choice = SimpleNamespace(message=SimpleNamespace(content=[{"image": "https://example.com/alibaba.png"}]))
    response = SimpleNamespace(status_code=200, output=SimpleNamespace(choices=[choice]))
    with patch("chibi.services.providers.alibaba.AioImageGeneration") as aio:
        call = AsyncMock(return_value=response)
        aio.call = call
        yield call


@pytest.fixture()
def grok_client() -> Iterator[SimpleNamespace]:
    """Patch the AsyncOpenAI client factory for the Grok provider."""
    images = SimpleNamespace(
        generate=AsyncMock(return_value=SimpleNamespace(data=[SimpleNamespace(url="https://example.com/grok.png")]))
    )
    fake_client = SimpleNamespace(images=images)
    with patch("chibi.services.providers.provider.AsyncOpenAI", return_value=fake_client):
        yield fake_client


@pytest.fixture()
def zhipu_request() -> Iterator[AsyncMock]:
    """Patch the shared RestApiFriendlyProvider HTTP entry point for ZhipuAI."""
    with patch.object(ZhipuAI, "_request", new_callable=AsyncMock) as request:
        request.return_value = SimpleNamespace(json=lambda: {"data": [{"url": "https://example.com/zhipu.png"}]})
        yield request


@pytest.fixture()
def minimax_request() -> Iterator[AsyncMock]:
    """Patch the shared RestApiFriendlyProvider HTTP entry point for Minimax."""
    with (
        patch.object(Minimax, "_request", new_callable=AsyncMock) as request,
        patch(
            "chibi.services.providers.minimax.download_media",
            new_callable=AsyncMock,
            return_value=b"image-bytes",
        ),
    ):
        request.return_value = SimpleNamespace(json=lambda: {"data": {"image_urls": ["https://example.com/mm.png"]}})
        yield request


@pytest.fixture()
def minimax_download() -> Iterator[AsyncMock]:
    """Patch the media downloader used by the Minimax image path."""
    with patch(
        "chibi.services.providers.minimax.download_media", new_callable=AsyncMock, return_value=b"image-bytes"
    ) as download:
        yield download


async def _generate_via_service(
    provider: Any,
    provider_name: str,
    model: str,
    **overrides: Any,
) -> list[str] | list[BytesIO]:
    """Run the real service-layer generate_image against a real provider instance.

    Args:
        provider: Real provider instance to register under ``provider_name``.
        provider_name: Provider name the user selected.
        model: Image model requested for the call.
        overrides: Optional per-call parameters forwarded to the tool: ``quality``,
            ``resolution``, ``aspect_ratio`` and ``images``.

    Returns:
        The provider result as returned by the service layer.
    """
    quality = overrides.get("quality")
    resolution = overrides.get("resolution")
    aspect_ratio = overrides.get("aspect_ratio")
    images = overrides.get("images")
    user = Mock()
    user.providers.get = Mock(return_value=provider)
    db = Mock()
    db.get_or_create_user = AsyncMock(return_value=user)
    db.count_image = AsyncMock()
    interface = Mock()
    interface.user_id = 42
    settings = SimpleNamespace(
        image_models_whitelist=[],
        models_whitelist=[],
        models_blacklist=[],
        image_generations_whitelist=[],
    )
    with patch("chibi.services.user.gpt_settings", settings):
        return await generate_image.__wrapped__(
            db,
            interface=interface,
            prompt="a cat",
            provider_name=provider_name,
            model=model,
            images=images,
            quality=quality,
            resolution=resolution,
            aspect_ratio=aspect_ratio,
        )


@pytest.mark.asyncio
async def test_gemini_pro_tier_and_aspect_reach_image_config(gemini_generate: AsyncMock) -> None:
    """A full per-call combo on gemini-3-pro-image resolves tier and aspect in the API config."""
    provider = Gemini(token=TEST_TOKEN)

    result = await _generate_via_service(
        provider, "Gemini", "models/gemini-3-pro-image", quality="high", resolution="4K", aspect_ratio="9:16"
    )

    await_args = gemini_generate.await_args
    assert await_args is not None
    image_config = await_args.kwargs["config"].image_config
    assert image_config.image_size == "4K"
    assert image_config.aspect_ratio == "9:16"
    assert isinstance(result[0], BytesIO)


@pytest.mark.asyncio
async def test_gemini_lite_4k_downgrades_to_1k(gemini_generate: AsyncMock, log_records: list[Any]) -> None:
    """A 4K request on the 1K-only Lite model downgrades to 1K with a warning."""
    provider = Gemini(token=TEST_TOKEN)

    await _generate_via_service(provider, "Gemini", "gemini-3.1-flash-lite-image", resolution="4K")

    await_args = gemini_generate.await_args
    assert await_args is not None
    image_config = await_args.kwargs["config"].image_config
    assert image_config.image_size == "1K"
    assert any("1K" in str(record) for record in log_records)


@pytest.mark.asyncio
async def test_openai_generation_full_combo_resolves_quality_and_size(openai_client: SimpleNamespace) -> None:
    """quality max plus 2K 16:9 resolve to quality high and a 2048x1152 size on gpt-image-2."""
    provider = OpenAI(token=TEST_TOKEN)

    await _generate_via_service(provider, "OpenAI", "gpt-image-2", quality="max", resolution="2K", aspect_ratio="16:9")

    kwargs = openai_client.images.generate.await_args.kwargs
    assert kwargs["quality"] == "high"
    assert kwargs["size"] == "2048x1152"
    assert kwargs["model"] == "gpt-image-2"


@pytest.mark.asyncio
async def test_openai_edit_path_resolves_quality_and_portrait_size(openai_client: SimpleNamespace) -> None:
    """The edit path honors per-call quality and a portrait aspect-tier size."""
    provider = OpenAI(token=TEST_TOKEN)

    await _generate_via_service(
        provider,
        "OpenAI",
        "gpt-image-2",
        quality="high",
        resolution="2K",
        aspect_ratio="9:16",
        images=[(b"ref", "image/png")],
    )

    kwargs = openai_client.images.edit.await_args.kwargs
    assert kwargs["quality"] == "high"
    width, height = (int(side) for side in kwargs["size"].split("x"))
    assert width < height
    assert width % 16 == 0 and height % 16 == 0


@pytest.mark.asyncio
async def test_alibaba_tier_and_aspect_reach_size_string(alibaba_call: AsyncMock) -> None:
    """A 2K tier with 16:9 becomes the DashScope size string 2048*1152."""
    provider = Alibaba(token=TEST_TOKEN)

    await _generate_via_service(provider, "Alibaba", "qwen-image-plus", resolution="2K", aspect_ratio="16:9")

    await_args = alibaba_call.await_args
    assert await_args is not None
    assert await_args.kwargs["size"] == "2048*1152"


@pytest.mark.asyncio
async def test_grok_quality_downgrade_and_tier_reach_payload(
    grok_client: SimpleNamespace, log_records: list[Any]
) -> None:
    """quality high degrades to medium and the 2K tier travels lowercase via extra_body on the 2.0 family."""
    provider = Grok(token=TEST_TOKEN)

    await _generate_via_service(provider, "Grok", "grok-imagine-image-2.0", quality="high", resolution="2K")

    kwargs = grok_client.images.generate.await_args.kwargs
    assert kwargs["quality"] == "medium"
    assert kwargs["extra_body"] == {"aspect_ratio": "16:9", "resolution": "2k"}
    assert any("downgraded" in str(record) for record in log_records)


@pytest.mark.asyncio
async def test_zhipu_explicit_size_reaches_payload(zhipu_request: AsyncMock) -> None:
    """An explicit WxH resolution replaces the registry default size in the ZhipuAI payload."""
    provider = ZhipuAI(token=TEST_TOKEN)

    await _generate_via_service(provider, "ZhipuAI", "glm-image", resolution="1024x1024")

    await_args = zhipu_request.await_args
    assert await_args is not None
    assert await_args.kwargs["data"]["size"] == "1024x1024"


@pytest.mark.asyncio
async def test_zhipu_glm_quality_is_always_hd(zhipu_request: AsyncMock) -> None:
    """glm-image carries only the hd quality level, whatever per-call quality is requested."""
    provider = ZhipuAI(token=TEST_TOKEN)

    await _generate_via_service(provider, "ZhipuAI", "glm-image", quality="high", resolution="1024x1024")

    await_args = zhipu_request.await_args
    assert await_args is not None
    assert await_args.kwargs["data"]["quality"] == "hd"


@pytest.mark.asyncio
async def test_zhipu_cogview_quality_maps_both_levels(zhipu_request: AsyncMock) -> None:
    """CogView requests map tool quality to the standard/hd API values."""
    provider = ZhipuAI(token=TEST_TOKEN)

    await _generate_via_service(provider, "ZhipuAI", "cogview-4-250304", quality="medium", resolution="1024x1024")
    await_args = zhipu_request.await_args
    assert await_args is not None
    assert await_args.kwargs["data"]["quality"] == "standard"

    await _generate_via_service(provider, "ZhipuAI", "cogview-4-250304", quality="high", resolution="1024x1024")
    await_args = zhipu_request.await_args
    assert await_args is not None
    assert await_args.kwargs["data"]["quality"] == "hd"


@pytest.mark.asyncio
async def test_minimax_aspect_reaches_payload(minimax_request: AsyncMock) -> None:
    """A supported per-call aspect replaces the global aspect in the Minimax payload."""
    provider = Minimax(token=TEST_TOKEN)

    await _generate_via_service(provider, "Minimax", "image-01", aspect_ratio="21:9")

    await_args = minimax_request.await_args
    assert await_args is not None
    assert await_args.kwargs["data"]["aspect_ratio"] == "21:9"
    assert "width" not in await_args.kwargs["data"]
    assert "height" not in await_args.kwargs["data"]


@pytest.mark.asyncio
async def test_minimax_explicit_size_reaches_payload_and_omits_aspect(
    minimax_request: AsyncMock, minimax_download: AsyncMock
) -> None:
    """An explicit WxH resolution is sent as width/height with aspect_ratio omitted."""
    provider = Minimax(token=TEST_TOKEN)

    result = await _generate_via_service(provider, "Minimax", "image-01", resolution="1024x768", aspect_ratio="21:9")

    await_args = minimax_request.await_args
    assert await_args is not None
    payload = await_args.kwargs["data"]
    assert payload["width"] == 1024
    assert payload["height"] == 768
    assert "aspect_ratio" not in payload
    assert "prompt_optimizer" not in payload
    minimax_download.assert_awaited_once_with(url="https://example.com/mm.png")
    assert isinstance(result[0], BytesIO)
    assert result[0].getvalue() == b"image-bytes"


@pytest.mark.asyncio
async def test_minimax_default_model_fallback(minimax_request: AsyncMock, minimax_download: AsyncMock) -> None:
    """A None model falls back to the provider default instead of serializing null."""
    provider = Minimax(token=TEST_TOKEN)

    result = await provider.get_images(prompt="a cat", model=None)

    await_args = minimax_request.await_args
    assert await_args is not None
    assert await_args.kwargs["data"]["model"] == "image-01"
    assert await_args.kwargs["data"]["aspect_ratio"] == gpt_settings.image_aspect_ratio
    assert len(result) == 1
    assert isinstance(result[0], BytesIO)


@pytest.mark.asyncio
async def test_unknown_model_falls_back_to_globals_with_warning(
    openai_client: SimpleNamespace, log_records: list[Any]
) -> None:
    """An unregistered model ignores per-call parameters and uses the global defaults."""
    provider = OpenAI(token=TEST_TOKEN)

    await _generate_via_service(provider, "OpenAI", "totally-custom-model", quality="high", resolution="2K")

    kwargs = openai_client.images.generate.await_args.kwargs
    assert kwargs["size"] == gpt_settings.image_size_openai
    assert kwargs["quality"] == provider.image_quality
    assert any("Unknown provider/model" in str(record) for record in log_records)
