from typing import Any, Literal, Optional, cast

from loguru import logger
from openai import NOT_GIVEN, Omit, omit
from openai.types import ImagesResponse, ReasoningEffort

from chibi.config import gpt_settings
from chibi.services.providers.image_capabilities import ImageGenParams, resolve_image_params
from chibi.services.providers.provider import OpenAIFriendlyProvider


class Grok(OpenAIFriendlyProvider):
    api_key = gpt_settings.grok_key
    chat_ready = True
    image_generation_ready = True
    moderation_ready = True
    vision_ready = True

    base_url = "https://api.x.ai/v1"
    name = "Grok"
    model_name_keywords = ["grok"]
    model_name_keywords_exclude = ["vision", "imag"]
    image_quality = omit
    image_size = None
    default_image_model = "grok-imagine-image-quality"
    default_model = "grok-4.6"
    default_moderation_model = "grok-4.20-0309-non-reasoning"
    default_vision_model = "grok-4.20-multi-agent-0309"
    presence_penalty = NOT_GIVEN
    frequency_penalty = omit
    image_n_choices = 1

    def _resolve_grok_image_call_params(
        self,
        model: str,
        image_params: ImageGenParams | None,
    ) -> tuple[str | Omit, str | None, str]:
        """Resolve per-call image parameters into (quality, resolution, aspect).

        ``None`` per-call params keep the current global behavior exactly: the
        class-level ``image_quality`` (``omit``, so quality is never sent), no
        resolution parameter and the global aspect ratio. Known capability
        families resolve the params through the registry: quality is only sent
        when a per-call value is given or the family default applies (the
        grok-imagine-2.0 family), the resolution tier is only sent when the tool
        call carries one, and the aspect degrades to the closest supported value
        with a warning. Unknown provider/model pairs fall back to the global
        behavior with the registry's unknown-model warning, never raising.

        Args:
            model: The image model the request targets.
            image_params: Raw per-call overrides, or ``None`` for global behavior.

        Returns:
            A (quality, resolution, aspect) triple for ``images.generate``: the
            quality is ``omit`` when it must not be sent, the resolution tier is
            ``None`` when it must not be sent.
        """
        if image_params is None:
            return self.image_quality, None, gpt_settings.image_aspect_ratio
        resolved = resolve_image_params(
            provider=self.name,
            model=model,
            quality=image_params.quality,
            resolution=image_params.resolution,
            aspect=image_params.aspect if image_params.aspect is not None else gpt_settings.image_aspect_ratio,
        )
        for warning in resolved.warnings:
            logger.warning(warning)
        # Quality is only sent when the tool call explicitly carries one: the
        # historical Grok payload never sent it (``omit``), and the registry's
        # family default (auto) equals the API default anyway.
        quality = (
            resolved.quality
            if image_params.quality is not None and resolved.quality is not None
            else (self.image_quality)
        )
        resolution = resolved.tier if image_params.resolution is not None else None
        aspect = resolved.aspect if resolved.aspect is not None else gpt_settings.image_aspect_ratio
        return quality, resolution, aspect

    async def _get_image_generation_response(
        self, prompt: str, model: str, image_params: ImageGenParams | None = None
    ) -> ImagesResponse:
        """Generate an image with the Grok Imagine API.

        Args:
            prompt: Text description of the image to generate.
            model: The image model name.
            image_params: Optional per-call quality/resolution/aspect overrides;
                None keeps the current global-default behavior.

        Returns:
            The images response from the Grok Imagine API.
        """
        quality, resolution, aspect = self._resolve_grok_image_call_params(model=model, image_params=image_params)
        # aspect_ratio and resolution are xAI extensions carried via extra_body;
        # the resolution tier is sent lowercase per the API examples ("1k", "2k").
        extra_body: dict[str, Any] = {"aspect_ratio": aspect}
        if resolution is not None:
            extra_body["resolution"] = resolution.lower()
        return await self.client.images.generate(
            model=model,
            prompt=prompt,
            n=gpt_settings.image_n_choices,
            quality=cast(
                "Optional[Literal['low', 'medium', 'high', 'xhigh', 'max', 'auto', 'standard', 'hd']] | Omit",
                quality,
            ),
            size=self.image_size,
            timeout=gpt_settings.timeout,
            response_format="url",
            extra_body=extra_body,
        )

    def get_reasoning_effort_value(self, model_name: str) -> ReasoningEffort | Omit | None:
        if "grok-3-mini" in model_name:
            return "high"
        return omit
