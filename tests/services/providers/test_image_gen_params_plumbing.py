"""Tests for ImageGenParams plumbing: construction, service-layer pass-through and model hints."""

from typing import Any
from unittest.mock import AsyncMock, Mock, patch

import pytest

from chibi.services.bot import handle_image_generation
from chibi.services.providers.image_capabilities import ImageGenParams
from chibi.services.providers.tools.media import GetAvailableImageModelsTool
from chibi.services.user import generate_image


def _mock_provider() -> Mock:
    """Build a mock image provider accepting every generation call."""
    provider = Mock()
    provider.name = "OpenAI"
    provider.default_image_model = "gpt-image-2"
    provider.get_images = AsyncMock(return_value=["https://example.com/result.png"])
    return provider


def _mock_db(provider: Mock, active_model: str | None = "gpt-image-2") -> Mock:
    """Build a mock database serving a user with the given active image selection."""
    user = Mock()
    user.providers.get = Mock(return_value=provider)
    user.get_active_image_provider = Mock(return_value=provider)
    user.get_active_image_model = Mock(return_value=active_model)
    db = Mock()
    db.get_or_create_user = AsyncMock(return_value=user)
    db.count_image = AsyncMock()
    return db


def _mock_interface() -> Mock:
    """Build a mock user interface with a fixed user id."""
    interface = Mock()
    interface.user_id = 42
    return interface


def _settings() -> Any:
    """Build a stand-in gpt_settings with every guard knob disabled."""
    from types import SimpleNamespace

    return SimpleNamespace(
        image_models_whitelist=[],
        models_whitelist=[],
        models_blacklist=[],
        image_generations_whitelist=[],
    )


def test_image_gen_params_defaults_are_all_none() -> None:
    """A default ImageGenParams carries no per-call overrides."""
    params = ImageGenParams()
    assert params.quality is None
    assert params.resolution is None
    assert params.aspect is None


def test_image_gen_params_construction() -> None:
    """All three per-call values are stored as given."""
    params = ImageGenParams(quality="high", resolution="1536x1024", aspect="16:9")
    assert params.quality == "high"
    assert params.resolution == "1536x1024"
    assert params.aspect == "16:9"


def test_image_gen_params_is_frozen() -> None:
    """ImageGenParams is immutable, matching the frozen dataclass convention."""
    params = ImageGenParams(quality="low")
    with pytest.raises(AttributeError):
        params.quality = "high"  # type: ignore[misc]


@pytest.mark.asyncio
async def test_service_layer_passes_per_call_params_to_provider() -> None:
    """The service layer wraps per-call values into ImageGenParams for the provider."""
    provider = _mock_provider()
    db = _mock_db(provider)
    interface = _mock_interface()

    with patch("chibi.services.user.gpt_settings", _settings()):
        await generate_image.__wrapped__(
            db,
            interface=interface,
            prompt="a cat",
            provider_name="OpenAI",
            model="gpt-image-2",
            quality="high",
            resolution="2K",
            aspect_ratio="9:16",
        )

    provider.get_images.assert_awaited_once_with(
        prompt="a cat",
        model="gpt-image-2",
        images=None,
        image_params=ImageGenParams(quality="high", resolution="2K", aspect="9:16"),
    )


@pytest.mark.asyncio
async def test_service_layer_without_params_passes_empty_params() -> None:
    """A request without per-call values yields an all-None ImageGenParams (global defaults)."""
    provider = _mock_provider()
    db = _mock_db(provider)
    interface = _mock_interface()

    with patch("chibi.services.user.gpt_settings", _settings()):
        await generate_image.__wrapped__(db, interface=interface, prompt="a cat", provider_name="OpenAI")

    provider.get_images.assert_awaited_once_with(
        prompt="a cat",
        model=None,
        images=None,
        image_params=ImageGenParams(),
    )


class _FakeImageInterface:
    """Minimal interface driving the ``/imagine`` handler."""

    def __init__(self) -> None:
        """Initialize empty capture buffers and a fixed user id."""
        self.user_id = 42
        self.sent_images: list[Any] = []
        self.user_data = "user 42"
        self.chat_data = "chat 42, thread 1"

    async def send_images(self, images: Any, reply: bool = True, **kwargs: Any) -> None:
        """Record an outgoing image batch.

        Args:
            images: Image payloads.
            reply: Ignored by the fake.
            **kwargs: Ignored by the fake.
        """
        self.sent_images.append(images)

    async def send_action_uploading_photo(self) -> None:
        """Accept the upload indicator ping used by the handler."""


@pytest.mark.asyncio
async def test_image_command_path_sends_no_per_call_params(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The ``/image`` command path reaches the provider without any per-call overrides."""
    interface = _FakeImageInterface()
    generate = AsyncMock(return_value=["https://example.com/result.png"])
    monkeypatch.setattr("chibi.services.bot.user_has_reached_images_generation_limit", AsyncMock(return_value=False))
    monkeypatch.setattr("chibi.services.bot.generate_image", generate)

    await handle_image_generation(prompt="a cat", interface=interface)

    generate.assert_awaited_once_with(interface=interface, prompt="a cat")
    assert interface.sent_images == [["https://example.com/result.png"]]


@pytest.mark.asyncio
async def test_models_listing_includes_capability_hints(monkeypatch: pytest.MonkeyPatch) -> None:
    """Registry-known models expose quality/tier/max-side/aspect hints in the listing."""
    from chibi.schemas.app import ModelChangeSchema

    models = [
        ModelChangeSchema(provider="Gemini", name="models/gemini-3-pro-image", image_generation=True),
        ModelChangeSchema(provider="SomeUnknown", name="custom-model", image_generation=True),
    ]

    async def _fake_get_models_available(user_id: int, image_generation: bool = False) -> list[ModelChangeSchema]:
        """Return the prepared model listing.

        Args:
            user_id: Requesting user id.
            image_generation: Ignored; the listing is pre-filtered.

        Returns:
            The prepared model listing.
        """
        return models

    monkeypatch.setattr("chibi.services.user.get_models_available", _fake_get_models_available)

    result = await GetAvailableImageModelsTool.function(user_id=42)

    listed = {entry["name"]: entry for entry in result["available_models"]}
    hints = listed["models/gemini-3-pro-image"]["capabilities"]
    assert hints["family"] == "gemini-3-pro-image"
    assert hints["resolution_tiers"] == ["1K", "2K", "4K"]
    assert hints["max_resolution_side_px"] == 4096
    assert "16:9" in hints["aspect_ratios"]
    assert hints["quality"] == []

    unknown_hints = listed["custom-model"]["capabilities"]
    assert unknown_hints is None
