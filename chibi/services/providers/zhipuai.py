from asyncio import sleep
from time import monotonic
from typing import Any
from urllib.parse import urljoin

from loguru import logger

from chibi.config import gpt_settings
from chibi.exceptions import NoModelSelectedError, NoResponseError, ServiceResponseError
from chibi.schemas.app import ModelChangeSchema, VideoResult
from chibi.services.image_capabilities import (
    ZHIPU_DEFAULT_IMAGE_SIZE,
    ImageGenParams,
    get_capability,
    resolve_image_params,
)
from chibi.services.providers.provider import OpenAIFriendlyProvider, RestApiFriendlyProvider, download_media

# Tool-level quality levels to ZhipuAI image API values; MEDIUM never reaches
# glm-image because its capability family only carries HIGH.
_ZHIPU_QUALITY_MAP = {"high": "hd", "medium": "standard"}


class ZhipuAI(OpenAIFriendlyProvider, RestApiFriendlyProvider):
    api_key = gpt_settings.zhipuai_key
    chat_ready = True
    moderation_ready = True
    video_generation_ready = True
    vision_ready = False

    name = "ZhipuAI"
    model_name_keywords = ["glm"]
    base_url = "https://api.z.ai/api/paas/v4/"
    default_model = "glm-5"
    default_image_model = "glm-image"
    default_video_model = "cogvideox-3"
    default_moderation_model = "glm-4-32b-0414-128k"
    default_vision_model = "GLM-4.6V-FlashX"

    @property
    def _headers(self) -> dict[str, str]:
        return {"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"}

    def get_model_display_name(self, model_name: str) -> str:
        return model_name.upper()

    async def get_available_models(
        self, image_generation: bool = False, video_generation: bool = False
    ) -> list[ModelChangeSchema] | None:
        if image_generation:
            image_models = [
                ModelChangeSchema(
                    provider=self.name, name="glm-image", display_name="GLM Image", image_generation=True
                ),
                ModelChangeSchema(
                    provider=self.name, name="cogview-4-250304", display_name="CogView 4", image_generation=True
                ),
            ]
            # The hardcoded listing must pass through the shared filter, otherwise
            # IMAGE_MODELS_WHITELIST cannot restrict what the model menu offers.
            return self.filter_and_return_list_of_models(models=image_models, image_generation=image_generation)
        if video_generation:
            return [
                ModelChangeSchema(
                    provider=self.name,
                    name="cogvideox-3",
                    display_name="CogVideoX 3",
                    image_generation=False,
                    video_generation=True,
                ),
            ]
        models = await super().get_available_models(image_generation=False, video_generation=video_generation)
        if models is None:
            return None

        additional_models = [
            ModelChangeSchema(
                provider=self.name, name="glm-4-32b-0414-128k", display_name="GLM 4 32B", image_generation=False
            ),
            ModelChangeSchema(
                provider=self.name, name="glm-4.7-flash", display_name="GLM 4.7 Flash", image_generation=False
            ),
            ModelChangeSchema(
                provider=self.name, name="glm-4.7-flashx", display_name="GLM 4.7 FlashX", image_generation=False
            ),
        ]
        models.extend(additional_models)
        return models

    def _resolve_image_call_size_and_quality(
        self, model: str, image_params: ImageGenParams | None
    ) -> tuple[str, str | None]:
        """Resolve per-call image parameters into a ``size`` string and a quality value.

        The zhipu-glm-image and zhipu-cogview-image capability families carry the
        documented size windows of the two model lines (glm-image: sides
        1024-2048px, divisible by 32, total pixels <= 2^22; CogView: sides
        512-2048px, divisible by 16, total pixels <= 2^21). Only an explicit WxH
        per-call resolution is honored; resolution tiers are ignored with registry
        warnings. Quality maps HIGH to ``hd`` and MEDIUM to ``standard``; the
        glm-image family only carries HIGH, so it can never receive ``standard``.
        ``None`` per-call params keep the registry default size and default
        quality. Unknown provider/model pairs fall back to the default size with a
        warning and no quality value, never raising.

        Args:
            model: The image model the request targets.
            image_params: Raw per-call overrides, or ``None`` for global behavior.

        Returns:
            A (``WIDTHxHEIGHT`` size string, quality) pair; the quality is
            ``None`` when the resolved family carries no quality level.
        """
        capability = get_capability(self.name, model)
        default_size = capability.default_size if capability is not None else None
        if default_size is None:
            default_size = ZHIPU_DEFAULT_IMAGE_SIZE
        if image_params is None:
            resolved = resolve_image_params(provider=self.name, model=model, default_size=default_size)
        else:
            resolved = resolve_image_params(
                provider=self.name,
                model=model,
                quality=image_params.quality,
                resolution=image_params.resolution,
                aspect=image_params.aspect,
                default_size=default_size,
            )
        for warning in resolved.warnings:
            logger.warning(warning)
        if resolved.width is not None and resolved.height is not None:
            size = f"{resolved.width}x{resolved.height}"
        else:
            size = default_size
        quality = _ZHIPU_QUALITY_MAP.get(resolved.quality) if resolved.quality is not None else None
        return size, quality

    async def get_images(
        self,
        prompt: str,
        model: str | None = None,
        images: list[tuple[bytes, str]] | None = None,
        image_params: ImageGenParams | None = None,
    ) -> list[str]:
        """Generate images from a text prompt.

        Args:
            prompt: Text description of the image to generate.
            model: Image model name. Defaults to the provider's default image model.
            images: Optional image input as (bytes, mime type) tuples. Not supported
                by this provider.
            image_params: Optional per-call quality/resolution/aspect overrides.
                None keeps the current global-default behavior; provided values
                are resolved through the capability registry (see
                ``_resolve_image_call_size_and_quality``).

        Returns:
            List of image URLs.

        Raises:
            ServiceResponseError: If image input is provided, which this provider
                does not support.
            NoResponseError: If the provider returns no image data.
        """
        model = model or self.default_image_model
        if images:
            raise ServiceResponseError(
                provider=self.name,
                model=model,
                detail="This provider does not support image input for image generation.",
            )
        url = "https://api.z.ai/api/paas/v4/images/generations"
        size, quality = self._resolve_image_call_size_and_quality(model=model, image_params=image_params)
        payload: dict[str, Any] = {"model": model, "prompt": prompt, "size": size}
        if quality is not None:
            payload["quality"] = quality
        response = await self._request(method="POST", url=url, data=payload)
        response_data = response.json()
        data = response_data.get("data")
        if not data:
            raise NoResponseError(provider=self.name, model=model, detail="Server returned no data")
        image_url = data[0].get("url")

        return [
            image_url,
        ]

    async def get_videos(
        self,
        model: str | None,
        prompt: str,
        image: bytes | str | None = None,
        duration: int | None = None,
        **kwargs: Any,
    ) -> VideoResult:
        """Generate a text-to-video clip via the ZhipuAI video API.

        Args:
            model: Video model name, or None for the provider default.
            prompt: Video generation prompt.
            image: Optional image input; text-to-video only, so must be None.
            duration: Optional clip length in seconds (5 or 10); ignored otherwise.
            kwargs: Additional provider-specific options.

        Returns:
            The fully downloaded video generation result.

        Raises:
            NotImplementedError: If an image input is provided.
            NoModelSelectedError: If no video model is selected.
        """
        if image is not None:
            raise NotImplementedError(f"{self.name} video generation supports text-to-video only for now")

        model = model or self.default_video_model
        if not model:
            raise NoModelSelectedError(provider=self.name, detail="No video generation model selected")

        payload: dict[str, Any] = {"model": model, "prompt": prompt}
        if duration is not None and duration in (5, 10):
            payload["duration"] = duration

        started = monotonic()
        response = await self._request(method="POST", url=urljoin(self.base_url, "videos/generations"), data=payload)
        task_id = response.json().get("id")
        if not task_id:
            raise NoResponseError(provider=self.name, model=model, detail="Server returned no task id")

        logger.info(f"[Video] {self.name}: submitted {model} task {task_id}")

        deadline = monotonic() + self.video_poll_timeout
        data: dict[str, Any] = {}
        poll_attempts = 0
        while True:
            if monotonic() > deadline:
                logger.error(
                    f"[Video] {self.name}: task {task_id} did not complete within "
                    f"{self.video_poll_timeout}s after {poll_attempts} poll attempts"
                )
                raise ServiceResponseError(
                    provider=self.name,
                    model=model,
                    detail=f"Video generation task {task_id} did not complete within {self.video_poll_timeout} s",
                )
            await sleep(self.video_poll_interval)
            poll_response = await self._request(method="GET", url=urljoin(self.base_url, f"async-result/{task_id}"))
            data = poll_response.json()
            task_status = str(data.get("task_status", "")).upper()
            poll_attempts += 1
            logger.debug(
                f"[Video] {self.name}: task {task_id} poll #{poll_attempts} "
                f"status={task_status} elapsed={monotonic() - started:.0f}s"
            )
            if task_status == "SUCCESS":
                break
            if task_status == "FAIL":
                logger.error(
                    f"[Video] {self.name}: task {task_id} finished with status {task_status} "
                    f"({data.get('message') or 'unknown error'})"
                )
                raise ServiceResponseError(
                    provider=self.name,
                    model=model,
                    detail=f"Video generation task {task_id} failed: {data.get('message') or 'unknown error'}",
                )

        video_result = data.get("video_result") or []
        video_url = video_result[0].get("url") if video_result else None
        if not video_url:
            raise NoResponseError(
                provider=self.name, model=model, detail=f"Completed task {task_id} returned no video URL"
            )

        try:
            video = await download_media(url=video_url)
        except Exception as e:
            raise ServiceResponseError(
                provider=self.name, model=model, detail=f"Failed to download the generated video: {e}"
            ) from e

        thumbnail: bytes | None = None
        cover_image_url = video_result[0].get("cover_image_url")
        if cover_image_url:
            try:
                thumbnail = await download_media(url=cover_image_url)
            except Exception as e:
                logger.warning(f"Failed to download the video cover image for {self.name}/{model}: {e}")

        logger.info(
            f"[Video] {self.name}: task {task_id} completed in {monotonic() - started:.0f}s "
            f"duration={duration} size={len(video)} bytes"
        )
        return VideoResult(video=video, thumbnail=thumbnail, duration=duration)
