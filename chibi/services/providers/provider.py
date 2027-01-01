import asyncio
import base64
import inspect
import json
import random
import re
from abc import ABC
from asyncio import sleep
from dataclasses import dataclass
from functools import wraps
from io import BytesIO
from typing import Any, Awaitable, Callable, Generic, Literal, Optional, ParamSpec, TypeVar, cast
from urllib.parse import urljoin

import httpx
import httpx2
from anthropic import APIConnectionError as AnthropicAPIConnectionError
from anthropic import AsyncClient, NotGiven, Omit
from anthropic import BadRequestError as AnthropicBadRequestError
from anthropic import InternalServerError as AnthropicInternalServerError
from anthropic import RateLimitError as AnthropicRateLimitError
from anthropic import omit as anthropic_omit
from anthropic.types import (
    AssistantMessageParam,
    CacheControlEphemeralParam,
    ContentBlockParam,
    InputJSONDelta,
    MessageParam,
    RedactedThinkingBlock,
    TextBlock,
    TextBlockParam,
    TextDelta,
    ThinkingBlock,
    ThinkingConfigEnabledParam,
    ThinkingConfigParam,
    ToolChoiceAnyParam,
    ToolChoiceToolParam,
    ToolParam,
    ToolResultBlockParam,
    ToolUseBlock,
    UserMessageParam,
)
from anthropic.types import (
    Message as AnthropicMessage,
)
from anthropic.types.tool_param import InputSchemaTyped
from httpx import Response
from httpx._types import QueryParamTypes, RequestData
from loguru import logger
from openai import (
    APIConnectionError,
    AsyncOpenAI,
    AsyncStream,
    AuthenticationError,
    BadRequestError,
    NotFoundError,
    OpenAIError,
    RateLimitError,
    omit,
)
from openai import NotGiven as OpenAINotGiven
from openai import Omit as OpenAIOmit
from openai.types import Image, ImagesResponse, ReasoningEffort
from openai.types.chat import (
    ChatCompletionAssistantMessageParam,
    ChatCompletionChunk,
    ChatCompletionFunctionToolParam,
    ChatCompletionMessageParam,
    ChatCompletionMessageToolCall,
    ChatCompletionSystemMessageParam,
    ChatCompletionToolMessageParam,
    ChatCompletionUserMessageParam,
)
from openai.types.chat.chat_completion import ChatCompletion, Choice
from openai.types.chat.chat_completion_message import ChatCompletionMessage
from openai.types.chat.chat_completion_message_tool_call import Function
from openai.types.completion_usage import CompletionUsage
from tenacity import (
    retry,
    retry_if_exception_type,
    retry_if_not_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from chibi.config import application_settings, gpt_settings
from chibi.constants import IMAGE_SIZE_OPENAI_LITERAL
from chibi.exceptions import (
    ContextLengthExceededError,
    NoApiKeyProvidedError,
    NoModelSelectedError,
    NoResponseError,
    NotAuthorizedError,
    ServiceConnectionError,
    ServiceRateLimitError,
    ServiceResponseError,
    SilentTurnError,
)
from chibi.interfaces.interface import UserInterface
from chibi.models import MODELS_DISCOVERY_TIMEOUT_SECONDS, Message, User
from chibi.schemas.app import (
    ChatResponseSchema,
    ModelChangeSchema,
    ModeratorsAnswer,
    VideoResult,
    VisionResultSchema,
)
from chibi.services import context_measurement
from chibi.services.context_note import attach_context_note
from chibi.services.image_capabilities import ImageGenParams, resolve_image_params
from chibi.services.metrics import MetricsService
from chibi.services.providers.streaming import (
    AckSentinelStreamSession,
    SayAnswerDeltaStreamer,
    delta_latched,
    delta_streaming_allowed,
    mark_non_streaming_fallback_spent,
    non_streaming_fallback_spent_error,
)
from chibi.services.providers.terminal_calls import (
    TERMINAL_TOOL_NAMES,
    anthropic_forced_tool_choice,
    append_repair_nudge,
    evaluate_turn_end,
    fold_terminal_calls_into_thoughts,
    forced_choice_applicable,
    honored_terminal_name,
    log_forced_choice_outcome,
    log_turn_misuse,
    offered_tool_definitions,
    offered_tools,
    partition_terminal_calls,
    plan_terminal_turn,
    resolve_turn_end_misuse,
)
from chibi.services.providers.tools import RegisteredChibiTools
from chibi.services.providers.tools.constants import MODERATOR_PROMPT
from chibi.services.providers.tools.schemas import ToolCallSchema, ToolResponseSchema
from chibi.services.providers.utils import (
    collect_volatile_context_note,
    get_usage_from_anthropic_response,
    get_usage_from_openai_response,
    get_usage_msg,
    is_context_overflow_signal,
    prepare_system_prompt,
    send_llm_thoughts,
)
from chibi.services.usage_cache import UsageCacheStore
from chibi.services.user import enforce_in_loop_budget

P = ParamSpec("P")
R = TypeVar("R")

# The chat path retries any Exception except the two outcomes that must reach the
# caller on the first attempt: a context overflow (the reactive recovery owns it)
# and a silent-turn misuse (an application-level verdict, not a transport failure).
CHAT_RETRY_PREDICATE = retry_if_exception_type(Exception) & retry_if_not_exception_type(
    (ContextLengthExceededError, SilentTurnError)
)


async def download_media(url: str, timeout: float = 120.0) -> bytes:
    """Download raw bytes from a provider-generated media URL.

    Provider video/audio URLs are short-lived, so the payload must be fetched
    immediately after the generation job finishes. Uses the same proxy and
    retry transport settings as the rest of the provider layer.

    Args:
        url: The media URL to download.
        timeout: Per-request timeout in seconds.

    Returns:
        The downloaded payload bytes.

    Raises:
        httpx.HTTPError: On any transport or HTTP-level failure.
    """
    transport = httpx.AsyncHTTPTransport(retries=gpt_settings.retries, proxy=gpt_settings.proxy)
    async with httpx.AsyncClient(
        transport=transport, timeout=timeout, proxy=gpt_settings.proxy, follow_redirects=True
    ) as client:
        response = await client.get(url)
        response.raise_for_status()
        return response.content


class RegisteredProviders:
    all: dict[str, type["Provider"]] = {}
    available: dict[str, type["Provider"]] = {}
    _availability_logged: bool = False

    def __init__(self, user_api_keys: dict[str, str] | None = None) -> None:
        self.tokens = {} if not user_api_keys else user_api_keys
        if gpt_settings.public_mode:
            self.available: dict[str, type["Provider"]] = {
                provider.name.lower(): provider
                for provider in RegisteredProviders.all.values()
                if provider.name in self.tokens
            }
        self._log_availability_once()

    @classmethod
    def _log_availability_once(cls) -> None:
        """Log the registered provider names once per process.

        Names only are logged, never key material, so the first registry
        construction makes the discovery situation diagnosable from the log.
        """
        if cls._availability_logged:
            return
        cls._availability_logged = True
        if not cls.available:
            logger.warning(
                "No providers are available: {} provider classes registered, none has an API key configured: {}",
                len(cls.all),
                ", ".join(sorted(cls.all)) or "none",
            )
            return
        logger.info(
            "Available providers ({}): {}",
            len(cls.available),
            ", ".join(sorted(cls.available)),
        )

    @classmethod
    def register(cls, provider: type["Provider"]) -> None:
        cls.all[provider.name.lower()] = provider

    @classmethod
    def register_as_available(cls, provider: type["Provider"]) -> None:
        cls.available[provider.name.lower()] = provider

    def get_api_key(self, provider: type["Provider"]) -> str | None:
        if not gpt_settings.public_mode:
            return provider.api_key

        if provider.name not in self.tokens:
            return None

        return self.tokens[provider.name]

    @property
    def available_instances(self) -> list["Provider"]:
        return [
            provider(token=self.get_api_key(provider))  # type: ignore
            for provider in self.available.values()
            if self.get_api_key(provider) is not None
        ]

    @property
    def chat_ready(self) -> dict[str, type["Provider"]]:
        return {provider_name: provider for provider_name, provider in self.available.items() if provider.chat_ready}

    @property
    def moderation_ready(self) -> dict[str, type["Provider"]]:
        return {
            provider_name: provider for provider_name, provider in self.available.items() if provider.moderation_ready
        }

    @property
    def vision_ready(self) -> dict[str, type["Provider"]]:
        return {provider_name: provider for provider_name, provider in self.available.items() if provider.vision_ready}

    @property
    def image_generation_ready(self) -> dict[str, type["Provider"]]:
        return {name: provider for name, provider in self.available.items() if provider.image_generation_ready}

    @property
    def video_generation_ready(self) -> dict[str, type["Provider"]]:
        """Video-capable providers that have an API key configured.

        Returns:
            Mapping of provider name to provider class for the video-capable providers.
        """
        return {name: provider for name, provider in self.available.items() if provider.video_generation_ready}

    @property
    def stt_ready(self) -> dict[str, type["Provider"]]:
        return {name: provider for name, provider in self.available.items() if provider.stt_ready}

    @property
    def tts_ready(self) -> dict[str, type["Provider"]]:
        return {name: provider for name, provider in self.available.items() if provider.tts_ready}

    @property
    def ocr_ready(self) -> dict[str, type["Provider"]]:
        return {name: provider for name, provider in self.available.items() if provider.ocr_ready}

    def get_instance(self, provider: type["Provider"]) -> Optional["Provider"]:
        api_key = self.get_api_key(provider)
        if not api_key:
            return None
        return provider(token=api_key)

    def get(self, provider_name: str) -> Optional["Provider"]:
        if provider_name.lower() not in self.available:
            return None
        provider = self.available[provider_name.lower()]
        return self.get_instance(provider=provider)

    @classmethod
    def get_class(cls, provider_name: str) -> Optional[type["Provider"]]:
        return cls.all.get(provider_name)

    @property
    def first_tts_ready(self) -> Optional["Provider"]:
        if provider := next(iter(self.tts_ready.values()), None):
            return self.get_instance(provider=provider)
        return None

    @property
    def first_stt_ready(self) -> Optional["Provider"]:
        if provider := next(iter(self.stt_ready.values()), None):
            return self.get_instance(provider=provider)
        return None

    @property
    def first_image_generation_ready(self) -> Optional["Provider"]:
        if provider := next(iter(self.image_generation_ready.values()), None):
            return self.get_instance(provider=provider)
        return None

    @property
    def first_video_generation_ready(self) -> "Provider | None":
        """First available video-capable provider instance, if any.

        Returns:
            A configured video provider instance, or None if there is none.
        """
        if provider := next(iter(self.video_generation_ready.values()), None):
            return self.get_instance(provider=provider)
        return None

    @property
    def first_chat_ready(self) -> Optional["Provider"]:
        for provider in self.chat_ready.values():
            if not (provider.default_model or "").strip():
                # A provider without a default model cannot back the implicit
                # chat fallback: selecting it would resolve to an empty model.
                continue
            return self.get_instance(provider=provider)
        return None

    @property
    def first_moderation_ready(self) -> Optional["Provider"]:
        if provider := next(reversed(self.moderation_ready.values()), None):
            return self.get_instance(provider=provider)
        return None

    @property
    def first_vision_ready(self) -> Optional["Provider"]:
        if provider := next(iter(self.vision_ready.values()), None):
            return self.get_instance(provider=provider)
        return None

    @property
    def first_ocr_ready(self) -> Optional["Provider"]:
        if provider := next(iter(self.ocr_ready.values()), None):
            return self.get_instance(provider=provider)
        return None


class Provider(ABC):
    api_key: str | None = None
    stt_ready: bool = False
    tts_ready: bool = False
    ocr_ready: bool = False
    chat_ready: bool = False
    vision_ready: bool = False
    moderation_ready: bool = False
    image_generation_ready: bool = False
    image_to_image_ready: bool = False
    video_generation_ready: bool = False

    name: str
    model_name_keywords: list[str] = []
    model_name_prefixes: list[str] = []
    model_name_keywords_exclude: list[str] = []

    default_model: str
    default_image_model: str | None = None
    default_video_model: str | None = None
    # Video generation polling: providers own the submit -> poll -> download
    # lifecycle inside get_videos, bounded by these settings.
    video_poll_interval: int = 15
    video_poll_timeout: int = 480
    default_stt_model: str | None = None
    default_tts_voice: str | None = None
    default_tts_model: str | None = None
    default_moderation_model: str | None = None
    default_vision_model: str | None = None
    default_ocr_model: str | None = None

    timeout: int = gpt_settings.timeout

    def __init__(self, token: str) -> None:
        self.token = token

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)

        if hasattr(cls, "name"):
            RegisteredProviders.register(cls)

        if cls.api_key:
            RegisteredProviders.register_as_available(cls)

    @property
    def stt_model(self) -> str:
        if model := (gpt_settings.stt_model or self.default_stt_model):
            return model
        raise ValueError("No default STT model set")

    @property
    def tts_model(self) -> str:
        if model := (gpt_settings.tts_model or self.default_tts_model):
            return model
        raise ValueError("No default TTS model set")

    @property
    def tts_voice(self) -> str:
        if voice := (gpt_settings.tts_voice or self.default_tts_voice):
            return voice
        raise ValueError("No default TTS voice set")

    async def get_chat_response(
        self,
        messages: list[Message],
        user: User,
        caller_storage_id: int,
        caller_thread_id: int,
        model: str | None = None,
        system_prompt: str = gpt_settings.assistant_prompt,
        interface: UserInterface | None = None,
        track_prompt_size: bool = False,
        max_tokens: int | None = None,
        tool_interface: UserInterface | None = None,
    ) -> tuple[ChatResponseSchema, list[Message]]:
        """Request a chat completion.

        Args:
            messages: Conversation messages.
            user: The user requesting the response.
            caller_storage_id: Session storage ID propagated from a parent request.
            caller_thread_id: Session thread ID propagated from a parent request.
            model: Model to use; falls back to the provider default when None.
            system_prompt: System prompt for the assistant.
            interface: Optional user interface for sending thoughts.
            track_prompt_size: When True, record the prompt size in UsageCacheStore.
            max_tokens: Optional per-call output-token cap; overrides the
                instance-level value at the completion call only. When None,
                the instance-level value (or the settings default) is used,
                exactly as before.

        Returns:
            The chat response and the updated message list.
        """
        raise NotImplementedError

    async def get_available_models(
        self, image_generation: bool = False, video_generation: bool = False
    ) -> list[ModelChangeSchema] | None:
        """Enumerate the models exposed by the provider.

        Returns:
            A list of models, or ``None`` when the fetch failed (network
            error, API error, unparsable response). An empty list means the
            fetch succeeded but the provider genuinely exposes zero models
            (or none matching the requested generation kind).
        """
        raise NotImplementedError

    def get_model_display_name(self, model_name: str) -> str:
        return model_name.replace("-", " ").title()

    async def transcribe(self, audio: BytesIO, model: str | None = None) -> str:
        raise NotImplementedError

    async def speech(self, text: str, voice: str | None = None, model: str | None = None) -> bytes:
        raise NotImplementedError

    async def moderate_command(self, cmd: str, model: str | None = None) -> ModeratorsAnswer:
        raise NotImplementedError

    async def vision(
        self, image: bytes, mime_type: str, model: str | None = None, prompt: str | None = None
    ) -> VisionResultSchema:
        raise NotImplementedError

    async def api_key_is_valid(self) -> bool:
        try:
            models = await self.get_available_models()
        except Exception:  # Some providers return 403, others - 400... Okay..
            return False
        return models is not None

    async def ocr(self, pdf: bytes, model: str | None = None) -> VisionResultSchema:
        raise NotImplementedError

    @classmethod
    def _model_name_has_prefix(cls, model_name: str) -> bool:
        if not cls.model_name_prefixes:
            return True
        for prefix in cls.model_name_prefixes:
            if model_name.startswith(prefix):
                return True
        return False

    @classmethod
    def _model_name_has_keyword(cls, model_name: str) -> bool:
        if not cls.model_name_keywords:
            return True
        for keyword in cls.model_name_keywords:
            if keyword in model_name:
                return True
        return False

    @classmethod
    def _model_name_has_keywords_exclude(cls, model_name: str) -> bool:
        if not cls.model_name_keywords_exclude:
            return False
        for keyword in cls.model_name_keywords_exclude:
            if keyword in model_name:
                return True
        return False

    @classmethod
    def is_chat_ready_model(cls, model_name: str) -> bool:
        return all(
            (
                cls._model_name_has_prefix(model_name),
                cls._model_name_has_keyword(model_name),
                not cls._model_name_has_keywords_exclude(model_name),
            )
        )

    @classmethod
    def is_image_ready_model(cls, model_name: str) -> bool:
        return "image" in model_name

    @staticmethod
    def adapt_tool_for_responses(tool: dict | ChatCompletionFunctionToolParam) -> dict[str, Any]:
        """Convert Chat Completions tool to Responses API format.

        Transforms nested function tool definition:
            {"type": "function", "function": {"name": ..., "description": ..., "parameters": ...}}
        To flat Responses API format:
            {"type": "function", "name": ..., "description": ..., "parameters": ..., "strict": False}

        Non-function tools pass through unchanged.

        Args:
            tool: Tool definition in Chat Completions format.

        Returns:
            Tool definition in Responses API format.
        """
        tool_dict = dict(tool)
        if tool_dict.get("type") != "function":
            return tool_dict

        func = tool_dict.get("function", {})
        return {
            "type": "function",
            "name": func.get("name"),
            "description": func.get("description"),
            "parameters": func.get("parameters"),
            "strict": False,
        }

    @classmethod
    def supports_image_input(cls, model: str) -> bool:
        """Check whether a specific model of this provider accepts image input for generation.

        Args:
            model: Model name to check.

        Returns:
            True if the model supports image-to-image input, False otherwise.
        """
        return False

    async def get_images(
        self,
        prompt: str,
        model: str | None,
        images: list[tuple[bytes, str]] | None = None,
        image_params: ImageGenParams | None = None,
    ) -> list[str] | list[BytesIO]:
        """Generate images from a text prompt.

        Args:
            prompt: Text description of the image to generate.
            model: Image model name, or None for the provider's default image model.
            images: Optional image input as (bytes, mime type) tuples for
                image-to-image generation.
            image_params: Optional per-call quality/resolution/aspect overrides.
                None keeps the current global-default behavior.

        Returns:
            List of image URLs or BytesIO objects with image data.

        Raises:
            NotImplementedError: Must be implemented by concrete providers.
        """
        raise NotImplementedError

    async def get_videos(
        self,
        model: str | None,
        prompt: str,
        image: bytes | str | None = None,
        duration: int | None = None,
        **kwargs: Any,
    ) -> VideoResult:
        """Generate a video and return the downloaded MP4 bytes.

        The implementation owns the whole lifecycle: submit the generation
        job, poll until completion and download the resulting MP4. ``image``
        and ``duration`` keep the signature ready for image-to-video (wave 2);
        text-to-video providers must raise when ``image`` is provided.

        Args:
            model: The video model to use (``None`` lets the provider pick its default).
            prompt: The text prompt describing the clip.
            image: Optional reference image (bytes or URL) for image-to-video.
            duration: Optional requested clip duration in seconds.
            **kwargs: Provider-specific extra parameters.

        Returns:
            A VideoResult with the downloaded video bytes.
        """
        raise NotImplementedError

    def _get_max_tokens_value(self, model_name: str) -> int:
        return getattr(self, "max_tokens", gpt_settings.max_tokens)

    def _get_temperature_value(self, model_name: str) -> float | OpenAIOmit:
        return getattr(self, "temperature", gpt_settings.temperature)

    async def call_functions(
        self,
        calls: list[ToolCallSchema],
        caller_model: str,
        caller_provider: str,
        caller_storage_id: int,
        caller_thread_id: int,
        user_id: int | None = None,
        interface: UserInterface | None = None,
        tool_interface: UserInterface | None = None,
    ) -> list[ToolResponseSchema]:
        """Execute tool calls, injecting the originating session identity.

        Every tool payload receives ``caller_storage_id``/``caller_thread_id``
        resolved from the interface when present, otherwise from the explicit
        caller options (sub-agent requests have no interface). Tools resolve
        their thread context via these fields when the interface is absent.

        ``tool_interface`` is a tool-layer-only override: it replaces the
        interface inside the injected tool payloads while every other LLM-loop
        seam (tool offering, terminal interception, turn-end validation,
        streaming) keeps seeing the original ``interface``. Sub-agent requests
        pass a detached identity-only interface here so media tools can resolve
        identity without gaining a user channel. When that interface carries a
        ``subagent_id``, the id is injected into every tool payload as
        ``caller_subagent_id`` so the tool_event frames emitted by the call
        can be attributed to the subagent instance; parent-level calls get no
        such key.

        Args:
            calls: Tool calls requested by the model.
            caller_model: The model that issued the tool calls.
            caller_provider: The provider that issued the tool calls.
            user_id: The storage ID of the user, or None if unavailable.
            interface: The interface of the top-level request, or None for
                internal (sub-agent) requests.
            tool_interface: Optional detached interface injected only into
                the tool payloads, or None to use ``interface``.
            caller_storage_id: Session storage ID propagated from a parent
                request without an interface, or None.
            caller_thread_id: Session thread ID propagated from a parent
                request without an interface, or None.

        Returns:
            The collected tool responses.
        """
        if interface is not None:
            context_storage_id: int | None = interface.storage_id
            context_thread_id: int | None = interface.thread_id
        else:
            context_storage_id = caller_storage_id
            context_thread_id = caller_thread_id

        tool_context: dict[str, Any] = {
            "user_id": user_id,
            "interface": tool_interface or interface,
            "caller_model": caller_model,
            "caller_provider": caller_provider,
            "caller_storage_id": context_storage_id,
            "caller_thread_id": context_thread_id,
        }
        subagent_id = getattr(tool_interface, "subagent_id", None)
        if isinstance(subagent_id, str) and subagent_id:
            tool_context["caller_subagent_id"] = subagent_id
        tool_coroutines = [
            RegisteredChibiTools.call(tool_name=call.tool_name, tools_args=tool_context | call.args) for call in calls
        ]
        results = await asyncio.gather(*tool_coroutines)
        return results

    def filter_and_return_list_of_models(
        self, models: list[ModelChangeSchema], image_generation: bool = False, video_generation: bool = False
    ) -> list[ModelChangeSchema]:
        """Filter a provider's model listing for the requested model kind.

        Image listings honor ``IMAGE_MODELS_WHITELIST`` exclusively: when the
        setting is non-empty, only its models survive and the global
        ``MODELS_WHITELIST`` / ``MODELS_BLACKLIST`` are not applied to image
        models. When it is unset, image listings follow the same global
        whitelist/blacklist rules as every other model kind.

        Args:
            models: Models reported by the provider.
            image_generation: Restrict the listing to image generation models.
            video_generation: Restrict the listing to video generation models.

        Returns:
            The filtered models, sorted by name in descending order.
        """
        all_models = sorted(models, key=lambda model: model.name, reverse=True)

        if image_generation:
            filtered_models = [model for model in all_models if model.image_generation]
            if gpt_settings.image_models_whitelist:
                return [model for model in filtered_models if model.name in gpt_settings.image_models_whitelist]
        elif video_generation:
            filtered_models = [model for model in all_models if model.video_generation]
        else:
            filtered_models = [model for model in all_models if self.is_chat_ready_model(model.name)]

        if gpt_settings.models_whitelist:
            return [model for model in filtered_models if model.name in gpt_settings.models_whitelist]

        if gpt_settings.models_blacklist:
            return [model for model in filtered_models if model.name not in gpt_settings.models_blacklist]

        return filtered_models


class _OpenAIChatStreamAccumulator:
    """Aggregate OpenAI Chat Completions stream chunks into a final response.

    Rebuilds fragmented ``delta.tool_calls`` (function arguments arrive in
    pieces, several parallel tool calls are keyed by index), keeps the
    ``reasoning_content`` split out of the body text, captures the usage
    carried by the usage-only final chunk (which has empty ``choices``) and
    tracks the earliest tool-call signal so the consumer can stop emitting
    live deltas for the rest of the turn (plan D2). The same accumulation also
    feeds a :class:`SayAnswerDeltaStreamer`, so a turn whose answer travels in
    the ``say`` tool call's ``text`` argument still streams that answer (see
    ``take_say_answer_delta``).
    """

    def __init__(self) -> None:
        """Initialize empty accumulation state."""
        self.content_parts: list[str] = []
        self.reasoning_parts: list[str] = []
        self.tool_call_signal: bool = False
        self.say_answer = SayAnswerDeltaStreamer()
        self._pending_say_answer: str = ""
        self._tool_calls: dict[int, dict[str, str]] = {}
        self._finish_reason: str | None = None
        self._usage: CompletionUsage | None = None
        self._completion_id: str = ""
        self._model: str = ""
        self._created: int = 0

    def take_say_answer_delta(self) -> str:
        """Return the ``say`` answer text the last chunk revealed, and forget it.

        Returns:
            The not-yet-emitted suffix of the followed ``say`` call's ``text``
            argument, or an empty string when the last chunk revealed none.
        """
        pending = self._pending_say_answer
        self._pending_say_answer = ""
        return pending

    def process_chunk(self, chunk: ChatCompletionChunk) -> str:
        """Consume one stream chunk and return the body-text delta to emit.

        Args:
            chunk: A single ChatCompletionChunk from the stream.

        Returns:
            The non-empty body text delta carried by the chunk, or an empty
            string when the chunk carries no body text (e.g. the usage-only
            final chunk).
        """
        self._completion_id = chunk.id or self._completion_id
        self._model = chunk.model or self._model
        self._created = chunk.created or self._created
        if chunk.usage:
            self._usage = chunk.usage
        if not chunk.choices:
            return ""
        choice = chunk.choices[0]
        if choice.finish_reason:
            self._finish_reason = choice.finish_reason
        delta = choice.delta
        reasoning_content = getattr(delta, "reasoning_content", None)
        if reasoning_content:
            self.reasoning_parts.append(reasoning_content)
        if delta.tool_calls:
            self.tool_call_signal = True
            for tool_call_delta in delta.tool_calls:
                slot = self._tool_calls.setdefault(tool_call_delta.index, {"id": "", "name": "", "arguments": ""})
                if tool_call_delta.id:
                    slot["id"] = tool_call_delta.id
                if tool_call_delta.function:
                    if tool_call_delta.function.name:
                        slot["name"] = tool_call_delta.function.name
                    if tool_call_delta.function.arguments:
                        slot["arguments"] += tool_call_delta.function.arguments
                self._pending_say_answer += self.say_answer.update(
                    tool_name=slot["name"] or None,
                    raw_arguments=slot["arguments"],
                    index=tool_call_delta.index,
                )
        text_delta = delta.content or ""
        if text_delta:
            self.content_parts.append(text_delta)
        return text_delta

    def build_tool_calls(self) -> list[ChatCompletionMessageToolCall]:
        """Build complete tool calls from the accumulated fragments.

        Returns:
            Tool calls ordered by their stream index.
        """
        return [
            ChatCompletionMessageToolCall(
                id=slot["id"],
                type="function",
                function=Function(name=slot["name"], arguments=slot["arguments"]),
            )
            for _, slot in sorted(self._tool_calls.items())
        ]

    def build_response(self) -> ChatCompletion:
        """Build the aggregated final ChatCompletion.

        Returns:
            A ChatCompletion equivalent to a non-streaming response, carrying
            the usage from the usage-only final chunk when the API sent one.
        """
        tool_calls = self.build_tool_calls()
        extra_fields: dict[str, Any] = {}
        if self.reasoning_parts:
            extra_fields["reasoning_content"] = "".join(self.reasoning_parts)
        message = ChatCompletionMessage(
            role="assistant",
            content="".join(self.content_parts) or None,
            tool_calls=tool_calls or None,
            **extra_fields,
        )
        choice = Choice(index=0, finish_reason=self._finish_reason or "stop", message=message)
        return ChatCompletion(
            id=self._completion_id or "streamed-completion",
            choices=[choice],
            created=self._created or 0,
            model=self._model,
            object="chat.completion",
            usage=self._usage,
        )


# Quality levels the OpenAI Images API accepts (superset of the legacy global
# ``image_quality`` setting; xhigh/max are valid for the newer gpt-image models).
_IMAGE_QUALITY_LEVELS = Literal["standard", "hd", "low", "medium", "high", "xhigh", "max", "auto"]


class OpenAIFriendlyProvider(Provider, Generic[P, R]):
    temperature: float | OpenAINotGiven | None = gpt_settings.temperature
    max_tokens: int | OpenAINotGiven | None = gpt_settings.max_tokens
    presence_penalty: float | OpenAINotGiven | None = gpt_settings.presence_penalty
    frequency_penalty: float | OpenAIOmit | None = gpt_settings.frequency_penalty
    image_quality: Literal["standard", "hd", "low", "medium", "high", "auto"] | OpenAIOmit = gpt_settings.image_quality
    image_size: IMAGE_SIZE_OPENAI_LITERAL | None = gpt_settings.image_size_openai
    base_url: str
    image_n_choices: int = gpt_settings.image_n_choices
    stream_include_usage: bool = True

    def __getattribute__(self, name: str) -> object:
        attr = super().__getattribute__(name)

        if callable(attr):
            if inspect.iscoroutinefunction(attr):
                attr_async_callable = cast(Callable[P, Awaitable[R]], attr)

                @wraps(attr_async_callable)
                async def async_wrapper(*args: P.args, **kwargs: P.kwargs) -> R | None:
                    model_name = cast(str, kwargs.get("model", "unknown"))
                    try:
                        return await attr_async_callable(*args, **kwargs)
                    except APIConnectionError:
                        raise ServiceConnectionError(provider=self.name, model=model_name)
                    except AuthenticationError:
                        raise NotAuthorizedError(provider=self.name, model=model_name)
                    except RateLimitError:
                        raise ServiceRateLimitError(provider=self.name, model=model_name)
                    except BadRequestError as e:
                        logger.error(e)
                        if e.code == "context_length_exceeded":
                            raise ContextLengthExceededError(provider=self.name, model=model_name)
                        raise ServiceResponseError(provider=self.name, model=model_name)
                    except OpenAIError as e:
                        logger.error(e)
                        raise ServiceResponseError(provider=self.name, model=model_name)

                return async_wrapper
            else:
                attr_callable = cast(Callable[P, R], attr)

                @wraps(attr_callable)
                def sync_wrapper(*args: P.args, **kwargs: P.kwargs) -> R | None:
                    return attr_callable(*args, **kwargs)

                return sync_wrapper

        return attr

    @property
    def client(self) -> AsyncOpenAI:
        if not self.token:
            raise NoApiKeyProvidedError(provider=self.name)
        return AsyncOpenAI(api_key=self.token, base_url=self.base_url)

    @client.setter
    def client(self, value: AsyncOpenAI) -> None:
        """Setter for client property to allow mocking in tests."""
        # Store the mock value in the instance __dict__ to bypass the property getter
        self.__dict__["_mock_client"] = value

    def get_client(self) -> AsyncOpenAI:
        """Get the client, checking for mock first."""
        if "_mock_client" in self.__dict__:
            return self.__dict__["_mock_client"]
        return self.client

    # SDK errors reaching this boundary are already converted into typed
    # GptException subclasses (see ``__getattribute__``), so only the
    # transport-level representatives are worth a retry; application-level
    # outcomes (the silent-turn error among them) are final.
    @retry(
        stop=stop_after_attempt(4),
        wait=wait_exponential(multiplier=20, min=30, max=180),
        retry=CHAT_RETRY_PREDICATE,
        reraise=True,
    )
    async def get_chat_response(
        self,
        messages: list[Message],
        user: User,
        caller_storage_id: int,
        caller_thread_id: int,
        model: str | None = None,
        system_prompt: str = gpt_settings.assistant_prompt,
        interface: UserInterface | None = None,
        track_prompt_size: bool = False,
        max_tokens: int | None = None,
        tool_interface: UserInterface | None = None,
    ) -> tuple[ChatResponseSchema, list[Message]]:
        model = model or self.default_model

        history_size = len(messages)
        conversation_mirror = list(messages)
        initial_messages = [msg.to_openai() for msg in messages]
        # The volatile context note travels on the last converted user message,
        # never on a Message object and never in the system payload. The
        # converted dicts are fresh, call-owned structures; a tenacity retry
        # re-converts from the (never-mutated) Message list, so no attempt can
        # inherit a previous attempt's note.
        attach_context_note(
            initial_messages,
            collect_volatile_context_note(user_id=user.id, interface=interface, conversation_messages=messages),
        )
        chat_response, _ = await self._get_chat_completion_response(
            messages=initial_messages.copy(),
            model=model,
            system_prompt=system_prompt,
            user=user,
            interface=interface,
            conversation_messages=conversation_mirror,
            track_prompt_size=track_prompt_size,
            caller_storage_id=caller_storage_id,
            caller_thread_id=caller_thread_id,
            max_tokens=max_tokens,
            tool_interface=tool_interface,
        )
        # Every loop iteration mirrors the messages it wants persisted into
        # the call-owned mirror copy (including normalized terminal messages
        # with their visibility), so the mirror's delta is the persisted
        # form of the turn and the caller's list is never mutated.
        new_messages = conversation_mirror[history_size:]
        return (chat_response, new_messages)

    async def _stream_chat_completion(
        self,
        completion_kwargs: dict[str, Any],
        interface: UserInterface | None,
    ) -> ChatCompletion:
        """Request a streamed Chat Completions completion and aggregate it.

        Emits one live delta per non-empty body-text chunk via the interface
        until the earliest tool-call signal in the stream; chunks that could
        still complete into a pure ACK sentinel are buffered by the gate owned
        by this streaming attempt's ``AckSentinelStreamSession``, so a
        pure-ACK answer never emits a delta.
        The ``text`` argument of the first ``say`` tool call is streamed too
        (through the same gate), so a turn whose visible answer travels in
        that call still reaches the client live while the turn runs.
        The accumulated chunks are rebuilt into a ChatCompletion equivalent to
        the non-streaming response (fragmented tool-call arguments, parallel
        tool calls, ``reasoning_content`` split and the usage-only final
        chunk included). The stream is always closed explicitly, also on
        cancellation.

        Args:
            completion_kwargs: Non-streaming request parameters shared with
                the fallback path.
            interface: The active user interface, if any.

        Returns:
            The aggregated final ChatCompletion.

        Raises:
            BadRequestError: When the API rejects the streaming request after
                live deltas were already emitted (the retry latch forbids a
                transparent re-request at that point).
            NotFoundError: When the API reports an unknown model after live
                deltas were already emitted.
            Exception: The error stored by this provider's already-spent
                non-streaming fallback attempt, re-raised on retry re-entry
                instead of issuing a second fallback. The latch is scoped to
                this provider, so other providers of the same failover walk
                keep their own fallback.
        """
        stream_kwargs: dict[str, Any] = {**completion_kwargs, "stream": True}
        if self.stream_include_usage:
            stream_kwargs["stream_options"] = {"include_usage": True}
        try:
            stream = cast(
                AsyncStream[ChatCompletionChunk],
                await self.client.chat.completions.create(**stream_kwargs),
            )
        except (BadRequestError, NotFoundError) as stream_error:
            # Some OpenAI-compatible gateways reject the streaming request
            # (e.g. unknown ``stream_options``) with a 400/404. The fallback to
            # a non-streaming request is handled here — inside the helper —
            # because the class-level ``__getattribute__`` error-conversion
            # wrapper turns raw SDK errors into ServiceResponseError before
            # they can reach any outer handler.
            if delta_latched(interface):
                raise
            if isinstance(stream_error, BadRequestError) and stream_error.code == "context_length_exceeded":
                raise
            spent_error = non_streaming_fallback_spent_error(interface, self.name)
            if spent_error is not None:
                raise spent_error
            logger.warning(
                f"{self.name}/{completion_kwargs.get('model', 'unknown')} rejected the streaming request "
                f"({stream_error}). Falling back to a non-streaming request."
            )
            try:
                return cast(ChatCompletion, await self.client.chat.completions.create(**completion_kwargs))
            except Exception as fallback_error:
                mark_non_streaming_fallback_spent(interface, self.name, fallback_error)
                raise
        accumulator = _OpenAIChatStreamAccumulator()
        async with AckSentinelStreamSession(interface) as deltas:
            try:
                async for chunk in stream:
                    text_delta = accumulator.process_chunk(chunk=chunk)
                    if text_delta and not accumulator.tool_call_signal:
                        await deltas.emit(text_delta)
                    say_answer_delta = accumulator.take_say_answer_delta()
                    if say_answer_delta:
                        await deltas.emit(say_answer_delta)
            finally:
                await stream.close()
        return accumulator.build_response()

    async def _get_chat_completion_response(
        self,
        messages: list[ChatCompletionMessageParam],
        model: str,
        user: User,
        caller_storage_id: int,
        caller_thread_id: int,
        system_prompt: str | None = None,
        interface: UserInterface | None = None,
        conversation_messages: list[Message] | None = None,
        track_prompt_size: bool = False,
        max_tokens: int | None = None,
        repair_used: bool = False,
        tool_interface: UserInterface | None = None,
    ) -> tuple[ChatResponseSchema, list[ChatCompletionMessageParam]]:
        dialog: list[ChatCompletionMessageParam]
        if not system_prompt:
            dialog = messages
        else:
            prepared_system_prompt = await prepare_system_prompt(
                base_system_prompt=system_prompt,
                user_id=user.id,
                interface=interface,
                conversation_messages=conversation_messages,
                thread_id=caller_thread_id,
            )
            system_message = ChatCompletionSystemMessageParam(role="system", content=prepared_system_prompt)
            dialog = [system_message] + messages

        # Forced choice (optimisation, never load-bearing — the turn-end
        # validator is the guarantee): the "required" form rather than the
        # named form {"type": "function", "function": {"name": ...}} because
        # the turn may legitimately end via either terminal tool and may
        # still need ordinary work calls first; "required" only demands that
        # the turn not end with prose. Applied only when the single switch is
        # on AND the request carries a user interface (exactly when the
        # terminal tools are offered per ruling D1).
        forced_tool_choice = forced_choice_applicable(interface=interface)
        completion_kwargs: dict[str, Any] = {
            "model": model,
            "messages": dialog,
            "temperature": self._get_temperature_value(model_name=model),
            "max_tokens": max_tokens if max_tokens is not None else self._get_max_tokens_value(model_name=model),
            "presence_penalty": self.presence_penalty,
            "frequency_penalty": self.frequency_penalty,
            "timeout": self.timeout,
            "tools": offered_tool_definitions(
                definitions=RegisteredChibiTools.get_tool_definitions(), interface=interface
            ),
            "tool_choice": "required" if forced_tool_choice else "auto",
            "reasoning_effort": self.get_reasoning_effort_value(model_name=model),
        }
        response: ChatCompletion
        if delta_streaming_allowed(interface):
            # The streaming helper handles its own pre-first-delta fallback to a
            # non-streaming request: raw SDK errors (BadRequestError/NotFoundError)
            # are converted into ServiceResponseError by the ``__getattribute__``
            # wrapper on the way out of any method call, so they can only be
            # handled inside the helper itself.
            response = await self._stream_chat_completion(completion_kwargs=completion_kwargs, interface=interface)
        else:
            response = await self.client.chat.completions.create(**completion_kwargs)
        choices: list[Choice] = response.choices

        if len(choices) == 0:
            raise ServiceResponseError(provider=self.name, model=model, detail="Unexpected (empty) response received")

        data = choices[0]
        answer: str = data.message.content or ""

        usage = get_usage_from_openai_response(response_message=response)
        if track_prompt_size:
            UsageCacheStore().store(
                user_id=user.id,
                thread_id=interface.thread_id if interface else 0,
                usage=usage,
                provider=self.name,
            )
            await context_measurement.persist_measured_usage(
                user_id=user.id,
                thread_id=interface.thread_id if interface else 0,
                usage=usage,
                provider=self.name,
                model=model,
                message_count=len(conversation_messages) if conversation_messages is not None else None,
            )
        if application_settings.is_influx_configured:
            MetricsService.send_usage_metrics(metric=usage, model=model, provider=self.name, user=user)
        usage_message = get_usage_msg(usage=usage)

        tool_calls: list[ChatCompletionMessageToolCall] | None = data.message.tool_calls  # type: ignore

        if not tool_calls:
            if forced_tool_choice:
                # The backend answered a forced request with prose: the force
                # was ignored. The validator still judges this ending.
                log_forced_choice_outcome(model=model, provider_name=self.name, interface=interface, outcome="ignored")
            if hasattr(data.message, "reasoning_content") and data.message.reasoning_content:
                await send_llm_thoughts(thoughts=data.message.reasoning_content, interface=interface)
                logger.log("THINK", data.message.reasoning_content)
            final_message = ChatCompletionAssistantMessageParam(**data.message.model_dump())  # type: ignore
            messages.append(final_message)
            if conversation_messages is not None:
                conversation_messages.append(Message.from_openai(cast(ChatCompletionMessageParam, final_message)))
            verdict = evaluate_turn_end(
                interface=interface,
                answer=answer,
                ended_by_terminal_call=False,
                terminal_tool_name=None,
                conversation=conversation_messages or [],
            )
            if verdict.outcome == "misuse":
                return await resolve_turn_end_misuse(
                    verdict=verdict,
                    model=model,
                    provider_name=self.name,
                    interface=interface,
                    repair_used=repair_used,
                    append_nudge=lambda nudge_text: append_repair_nudge(
                        nudge_text=nudge_text,
                        messages=messages,
                        conversation_messages=conversation_messages,
                        to_wire=lambda text: ChatCompletionUserMessageParam(role="user", content=text),
                    ),
                    reissue=lambda retried: self._get_chat_completion_response(
                        messages=messages,
                        model=model,
                        user=user,
                        system_prompt=system_prompt,
                        interface=interface,
                        conversation_messages=conversation_messages,
                        track_prompt_size=track_prompt_size,
                        caller_storage_id=caller_storage_id,
                        caller_thread_id=caller_thread_id,
                        max_tokens=max_tokens,
                        repair_used=retried,
                        tool_interface=tool_interface,
                    ),
                )
            if verdict.misuse is not None:
                log_turn_misuse(
                    model=model,
                    provider_name=self.name,
                    interface=interface,
                    kind=verdict.misuse,
                    action="degraded_visible",
                )
            elif repair_used:
                log_turn_misuse(
                    model=model, provider_name=self.name, interface=interface, kind=None, action="recovered"
                )
            return ChatResponseSchema(answer=answer, provider=self.name, model=model, usage=usage), messages

        # Tool calls handling
        logger.log("CALL", f"{model} requested the call of {len(tool_calls)} tools.")

        thoughts = answer or "No thoughts"
        if answer:
            await send_llm_thoughts(thoughts=thoughts, interface=interface)
        logger.log("THINK", f"{model}: {thoughts}. {usage_message}")

        calls = [
            ToolCallSchema(
                tool_name=tool_call.function.name,
                args=json.loads(tool_call.function.arguments),
            )
            for tool_call in tool_calls
        ]

        # Terminal tools (say / ack_silently) end the turn: they are never
        # dispatched and never receive a tool result — a result would send
        # the turn back to the model and reproduce the infinite ack loop
        # (design §3.2, recon C7). The branch sits between the parsed-calls
        # comprehension and the call_functions invocation on purpose.
        terminal_calls, work_calls = partition_terminal_calls(calls)
        if terminal_calls:
            if work_calls:
                # A backend ignored the parallel-tool-use ban and emitted a
                # terminal call alongside work calls: run the work calls,
                # drop the terminal entries and let the model terminate
                # cleanly on a later step (design §3.2, mixed-message case).
                logger.warning(
                    f"{model} emitted a terminal call ({terminal_calls[0].tool_name}) together with "
                    f"{len(work_calls)} work call(s); folding the terminal text and continuing the turn."
                )
                answer = fold_terminal_calls_into_thoughts(thoughts=answer, terminal_calls=terminal_calls)
                tool_calls = [
                    tool_call for tool_call in tool_calls if tool_call.function.name not in TERMINAL_TOOL_NAMES
                ]
                calls = work_calls
            else:
                plan = plan_terminal_turn(terminal_calls=terminal_calls, thoughts=answer)
                logger.log("CALL", f"{model} called the terminal tool {terminal_calls[0].tool_name}; ending the turn.")
                if forced_tool_choice:
                    log_forced_choice_outcome(
                        model=model, provider_name=self.name, interface=interface, outcome="honoured"
                    )
                verdict = evaluate_turn_end(
                    interface=interface,
                    answer=plan.answer,
                    ended_by_terminal_call=True,
                    terminal_tool_name=honored_terminal_name(terminal_calls),
                    conversation=conversation_messages or [],
                )
                if verdict.outcome != "misuse" and repair_used:
                    log_turn_misuse(
                        model=model, provider_name=self.name, interface=interface, kind=None, action="recovered"
                    )
                if conversation_messages is not None and plan.message is not None:
                    conversation_messages.append(plan.message)
                if verdict.outcome == "misuse":
                    return await resolve_turn_end_misuse(
                        verdict=verdict,
                        model=model,
                        provider_name=self.name,
                        interface=interface,
                        repair_used=repair_used,
                        append_nudge=lambda nudge_text: append_repair_nudge(
                            nudge_text=nudge_text,
                            messages=messages,
                            conversation_messages=conversation_messages,
                            to_wire=lambda text: ChatCompletionUserMessageParam(role="user", content=text),
                        ),
                        reissue=lambda retried: self._get_chat_completion_response(
                            messages=messages,
                            model=model,
                            user=user,
                            system_prompt=system_prompt,
                            interface=interface,
                            conversation_messages=conversation_messages,
                            track_prompt_size=track_prompt_size,
                            caller_storage_id=caller_storage_id,
                            caller_thread_id=caller_thread_id,
                            max_tokens=max_tokens,
                            repair_used=retried,
                            tool_interface=tool_interface,
                        ),
                    )
                return ChatResponseSchema(
                    answer=plan.answer, provider=self.name, model=model, usage=usage, visibility=plan.visibility
                ), messages

        results = await self.call_functions(
            calls=calls,
            caller_model=model,
            caller_provider=self.name,
            user_id=user.id,
            interface=interface,
            caller_storage_id=caller_storage_id,
            caller_thread_id=caller_thread_id,
            tool_interface=tool_interface,
        )

        for tool_call, result in zip(tool_calls, results):
            # Temporary hotfix: preserve reasoning_content for DeepSeek/Moonshot thinking mode
            message_dict: dict[str, Any] = {
                "role": "assistant",
                "content": answer,
                "tool_calls": [
                    {
                        "id": tool_call.id,
                        "type": "function",
                        "function": {
                            "name": tool_call.function.name,
                            "arguments": tool_call.function.arguments,
                        },
                    }
                ],
            }
            # Add reasoning_content if present (DeepSeek-Reasoner, Moonshot KIMI, etc.)
            if hasattr(data.message, "reasoning_content") and data.message.reasoning_content:
                await send_llm_thoughts(thoughts=data.message.reasoning_content, interface=interface)
                logger.log("THINK", data.message.reasoning_content)
                message_dict["reasoning_content"] = data.message.reasoning_content

            messages.append(message_dict)  # type: ignore
            tool_result_message = ChatCompletionToolMessageParam(
                tool_call_id=tool_call.id,
                role="tool",
                content=result.model_dump_json(),
            )
            messages.append(tool_result_message)
            if conversation_messages is not None:
                conversation_messages.append(Message.from_openai(cast(ChatCompletionMessageParam, message_dict)))
                conversation_messages.append(Message.from_openai(tool_result_message))

        logger.log("CALL", "All the function results have been obtained. Returning them to the LLM...")
        if conversation_messages is not None:
            # In-loop budget check: the request about to be re-sent has grown
            # with the tool traffic above. The mask is computed over the
            # Message mirror; the same mask filters BOTH lists and the
            # filtered mirror is passed into the recursion, so the mirror
            # stays in lockstep with the request list on every later check
            # of the turn.
            keep_mask = await enforce_in_loop_budget(
                provider=self,
                model=model,
                storage_id=caller_storage_id,
                thread_id=caller_thread_id,
                conversation_messages=conversation_messages,
            )
            if not all(keep_mask):
                messages = [item for index, item in enumerate(messages) if keep_mask[index]]
                conversation_messages = [msg for msg, keep in zip(conversation_messages, keep_mask) if keep]
        return await self._get_chat_completion_response(
            messages=messages,
            model=model,
            user=user,
            system_prompt=system_prompt,
            interface=interface,
            conversation_messages=conversation_messages,
            track_prompt_size=track_prompt_size,
            caller_storage_id=caller_storage_id,
            caller_thread_id=caller_thread_id,
            max_tokens=max_tokens,
            repair_used=repair_used,
            tool_interface=tool_interface,
        )

    def get_reasoning_effort_value(self, model_name: str) -> ReasoningEffort | OpenAIOmit | None:
        return omit

    async def moderate_command(self, cmd: str, model: str | None = None) -> ModeratorsAnswer:
        moderator_model = model or self.default_moderation_model or self.default_model
        system_message = ChatCompletionSystemMessageParam(role="system", content=MODERATOR_PROMPT)

        messages = [
            Message(role="user", content=cmd).to_openai(),
        ]

        dialog: list[ChatCompletionMessageParam] = [system_message] + messages
        temperature = (
            1 if moderator_model.startswith("o") or "mini" in moderator_model or "nano" in moderator_model else 0.0
        )
        response: ChatCompletion = await self.client.chat.completions.create(
            model=moderator_model,
            messages=dialog,
            temperature=temperature,
            max_completion_tokens=1024,
            presence_penalty=self.presence_penalty,  # type: ignore
            frequency_penalty=self.frequency_penalty,
            timeout=self.timeout,
            reasoning_effort=self.get_reasoning_effort_value(model_name=moderator_model),
        )

        choices: list[Choice] = response.choices

        if len(choices) == 0:
            raise ServiceResponseError(
                provider=self.name, model=moderator_model, detail="Unexpected (empty) response received"
            )

        data = choices[0]
        answer: str = data.message.content or ""

        usage = get_usage_from_openai_response(response_message=response)
        if application_settings.is_influx_configured:
            MetricsService.send_usage_metrics(metric=usage, model=moderator_model, provider=self.name)
        # usage_message = get_usage_msg(usage=usage)
        answer = answer.strip("```")
        answer = answer.strip("json")
        answer = answer.strip()
        try:
            result_data = json.loads(answer)
        except Exception:
            logger.error(f"Error parsing moderator's response: {answer}")
            return ModeratorsAnswer(verdict="declined", reason=answer, status="error")

        verdict = result_data.get("verdict", "declined")
        if verdict == "accepted":
            return ModeratorsAnswer(verdict="accepted", status="ok")

        reason = result_data.get("reason", None)
        if reason is None:
            logger.error(f"Moderator did not provide reason properly: {answer}")

        return ModeratorsAnswer(verdict="declined", reason=reason, status="operation aborted")

    async def get_available_models(
        self, image_generation: bool = False, video_generation: bool = False
    ) -> list[ModelChangeSchema] | None:
        try:
            models = await self.client.models.list(timeout=MODELS_DISCOVERY_TIMEOUT_SECONDS)
        except Exception as e:
            logger.error(f"Failed to get available models for provider {self.name} due to exception: {e}")
            return None

        all_models = [
            ModelChangeSchema(
                provider=self.name,
                name=model.id,
                display_name=self.get_model_display_name(model.id),
                image_generation=self.is_image_ready_model(model.id),
                video_generation=False,
            )
            for model in models.data
        ]
        return self.filter_and_return_list_of_models(
            models=all_models, image_generation=image_generation, video_generation=video_generation
        )

    def _resolve_image_call_params(
        self,
        model: str,
        image_params: ImageGenParams | None,
    ) -> tuple[_IMAGE_QUALITY_LEVELS | OpenAIOmit, str | None]:
        """Resolve per-call image parameters into (quality, size) for the Images API.

        ``None`` per-call params keep the current global behavior exactly: the
        class-level ``image_quality`` / ``image_size`` values. Known capability
        families (the gpt-image models) resolve the params through the registry,
        with the global settings used as defaults for omitted per-call fields and
        degradation warnings logged. Unknown provider/model pairs fall back to the
        global values with a warning, never raising.

        Args:
            model: The image model the request targets.
            image_params: Raw per-call overrides, or ``None`` for global behavior.

        Returns:
            A (quality, size) pair ready for ``images.generate`` / ``images.edit``.
        """
        if image_params is None:
            return cast("_IMAGE_QUALITY_LEVELS | OpenAIOmit", self.image_quality), self.image_size
        resolved = resolve_image_params(
            provider=self.name,
            model=model,
            quality=image_params.quality if image_params.quality is not None else gpt_settings.image_quality,
            resolution=image_params.resolution,
            aspect=image_params.aspect,
            default_size=self.image_size,
        )
        for warning in resolved.warnings:
            logger.warning(warning)
        quality = resolved.quality if resolved.quality is not None else self.image_quality
        size = f"{resolved.width}x{resolved.height}" if resolved.width and resolved.height else self.image_size
        return cast("_IMAGE_QUALITY_LEVELS | OpenAIOmit", quality), size

    async def _get_image_generation_response(
        self,
        prompt: str,
        model: str,
        image_params: ImageGenParams | None = None,
    ) -> ImagesResponse:
        quality, size = self._resolve_image_call_params(model=model, image_params=image_params)
        return await self.client.images.generate(
            model=model,
            prompt=prompt,
            n=gpt_settings.image_n_choices,
            quality=cast(
                "Optional[Literal['low', 'medium', 'high', 'xhigh', 'max', 'auto', 'standard', 'hd']] | OpenAIOmit",
                quality,
            ),
            size=size,
            timeout=gpt_settings.timeout,
            response_format="url",
        )

    async def get_images(
        self,
        prompt: str,
        model: str | None = None,
        images: list[tuple[bytes, str]] | None = None,
        image_params: ImageGenParams | None = None,
    ) -> list[str] | list[BytesIO]:
        """Generate images from a text prompt.

        Args:
            prompt: Text description of the image to generate.
            model: Image model name. Defaults to the provider's default image model.
            images: Optional image input as (bytes, mime type) tuples. Not supported
                by this base implementation.
            image_params: Optional per-call quality/resolution/aspect overrides.
                None keeps the current global-default behavior.

        Returns:
            List of image URLs or BytesIO objects with image data.

        Raises:
            NoModelSelectedError: If no image model is selected.
            ServiceResponseError: If the provider returns no image data, or if
                image input is provided, which this base implementation does not
                support.
        """
        model = model or self.default_image_model
        if not model:
            raise NoModelSelectedError(provider=self.name, detail="No image generation model selected")
        if images:
            raise ServiceResponseError(
                provider=self.name,
                model=model,
                detail="This provider does not support image input for image generation.",
            )
        response = await self._get_image_generation_response(prompt=prompt, model=model, image_params=image_params)
        if not response.data:
            raise ServiceResponseError(provider=self.name, model=model, detail="No image data received.")

        image_data: list[Image] = response.data

        if response.data[0].url:
            return [image.url for image in image_data if image.url]

        return [BytesIO(base64.b64decode(image.b64_json)) for image in image_data if image.b64_json]

    async def vision(
        self,
        image: bytes,
        mime_type: str,
        model: str | None = None,
        prompt: str | None = None,
    ) -> VisionResultSchema:
        model = model or self.default_vision_model
        if not model:
            raise NoModelSelectedError(provider=self.name, detail="No vision model selected")
        prompt = prompt or "Describe the image in detail."
        logger.info(f"[{self.name}] Analyzing image with model {model}...")

        # Encode image to base64
        image_base64 = base64.b64encode(image).decode("utf-8")
        data_url = f"data:{mime_type};base64,{image_base64}"

        # Use parse() for structured output with Pydantic models
        response = await self.get_client().chat.completions.parse(
            model=model,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {
                            "type": "image_url",
                            "image_url": {"url": data_url, "detail": "high"},
                        },
                    ],
                }
            ],
            response_format=VisionResultSchema,
            max_tokens=4096,
        )

        if not response.choices:
            raise ServiceResponseError(
                provider=self.name,
                model=model,
                detail=f"Could not analyze image: empty response: {response}",
            )

        result = response.choices[0].message
        if not result or not result.parsed:
            raise ServiceResponseError(
                provider=self.name,
                model=model,
                detail=f"Could not analyze image: empty response: {response}",
            )

        logger.info(f"[{self.name}] Image analyzed successfully: {result.parsed.short_description}...")
        return result.parsed

    async def transcribe(self, audio: BytesIO, model: str | None = None) -> str:
        model = model or self.stt_model
        logger.info(f"[{self.name}] Transcribing audio with model {model}...")
        response = await self.client.audio.transcriptions.create(
            model=model,
            file=("voice.ogg", audio.getvalue()),
        )
        if response:
            logger.info(f"[{self.name}] Transcribed text: {response.text}")
            return response.text
        raise ValueError("Could not transcribe audio message")

    async def speech(self, text: str, voice: str | None = None, model: str | None = None) -> bytes:
        voice = voice or self.tts_voice
        model = model or self.tts_model
        logger.info(f"[{self.name}] Recording a voice message with model {model}...")
        response = await self.client.audio.speech.create(
            model=model,
            voice=voice,
            input=text,
        )
        return await response.aread()


class RestApiFriendlyProvider(Provider):
    @property
    def _headers(self) -> dict[str, str]:
        raise NotImplementedError

    def get_async_httpx_client(self) -> httpx.AsyncClient:
        transport = httpx.AsyncHTTPTransport(retries=gpt_settings.retries, proxy=gpt_settings.proxy)
        return httpx.AsyncClient(transport=transport, timeout=gpt_settings.timeout)

    def get_async_httpx2_client(self) -> httpx2.AsyncClient:
        transport = httpx2.AsyncHTTPTransport(retries=gpt_settings.retries, proxy=gpt_settings.proxy)
        return httpx2.AsyncClient(transport=transport, timeout=gpt_settings.timeout)

    async def _request(
        self,
        method: str,
        url: str,
        data: RequestData | None = None,
        params: QueryParamTypes | None = None,
        headers: dict[str, str] | None = None,
    ) -> Response:
        if not self.token:
            raise NoApiKeyProvidedError(provider=self.name)

        try:
            async with self.get_async_httpx_client() as client:
                response = await client.request(
                    method=method,
                    url=url,
                    json=data,
                    headers=headers or self._headers,
                    params=params,
                )
        except Exception as e:
            logger.error(f"An error occurred while calling the {self.name} API: {e}")
            raise ServiceResponseError(provider=self.name, detail=str(e))

        if response.status_code == 200:
            return response

        logger.error(
            f"Unexpected response from {self.name} API. Status code: {response.status_code}. Data: {response.text}"
        )
        if response.status_code == 401:
            raise NotAuthorizedError(provider=self.name)
        if response.status_code == 429:
            raise ServiceRateLimitError(provider=self.name)
        detail: str | None = None
        try:
            base_resp = response.json().get("base_resp")
        except Exception:
            base_resp = None
        if isinstance(base_resp, dict):
            status_code = base_resp.get("status_code")
            status_msg = base_resp.get("status_msg")
            if status_code is not None or status_msg is not None:
                detail = f"status_code: {status_code}, status_msg: {status_msg}"
        if detail:
            raise ServiceResponseError(provider=self.name, detail=detail)
        raise ServiceResponseError(
            provider=self.name,
            detail=f"status_code: {response.status_code}, body: {response.text[:200]}",
        )


@dataclass(frozen=True)
class GeneratedContent:
    """One resolved Anthropic generation together with the request decisions behind it.

    Attributes:
        message: The aggregated Anthropic response message.
        forced_tool_choice_sent: Whether the request carried a forced
            tool_choice on the wire. The forced-choice guard may drop the
            force (enabled thinking makes the combination a hard 400), and
            the outcome instrumentation must not count a force that was
            never sent.
    """

    message: AnthropicMessage
    forced_tool_choice_sent: bool


def _anthropic_thinking_wire_value(
    budget_tokens: int,
    max_tokens: int | None,
    default_max_tokens: int,
) -> tuple[ThinkingConfigParam | Omit, ThinkingConfigEnabledParam | None]:
    """Resolve the thinking request configuration, clamping the budget to the output cap.

    A budget of 0 keeps thinking off and maps to the SDK ``omit`` sentinel,
    so the wire request is identical to one built without the parameter. A
    positive budget is clamped to the output cap minus 1024 reasoning
    overhead; Anthropic rejects budgets below 1024, so a clamp that falls
    under that floor disables thinking instead of sending a request the
    server would reject.

    Args:
        budget_tokens: The configured thinking budget (``anthropic_thinking_budget``).
        max_tokens: Optional per-call output-token cap.
        default_max_tokens: The instance-level output-token cap used when
            ``max_tokens`` is None.

    Returns:
        A ``(wire value, guard mapping)`` pair: the wire value is the SDK
        sentinel when thinking is off, the guard mapping is the enabled
        config when thinking is on and None otherwise.
    """
    if budget_tokens <= 0:
        return anthropic_omit, None
    effective_max_tokens = max_tokens if max_tokens is not None else default_max_tokens
    clamped_budget = min(budget_tokens, effective_max_tokens - 1024)
    if clamped_budget < 1024:
        logger.warning(
            f"anthropic_thinking_budget={budget_tokens} does not fit the effective max_tokens="
            f"{effective_max_tokens} (thinking needs budget + 1024); disabling thinking for this request."
        )
        return anthropic_omit, None
    thinking = ThinkingConfigEnabledParam(type="enabled", budget_tokens=clamped_budget, display="summarized")
    return thinking, thinking


def _warn_thinking_temperature_conflict(temperature: float | None) -> None:
    """Warn when enabled thinking meets a temperature the server may reject.

    Enabled thinking requires temperature 1 or an absent temperature; the
    configured value is never silently rewritten, the warning only makes the
    combination visible before the server answers.

    Args:
        temperature: The temperature value actually sent on the wire, or
            None when the request carries no temperature.
    """
    if temperature is not None and temperature != 1:
        logger.warning(
            f"Thinking is enabled but temperature={temperature} is configured: enabled thinking requires "
            "temperature 1 (or no temperature at all), and the server may reject the request. "
            "Unset or align the temperature to keep thinking working."
        )


class AnthropicFriendlyProvider(RestApiFriendlyProvider):
    frequency_penalty: float | NotGiven | None = gpt_settings.frequency_penalty
    max_tokens: int = gpt_settings.max_tokens
    presence_penalty: float | NotGiven = gpt_settings.presence_penalty
    temperature: float | Omit = gpt_settings.temperature
    base_url: str = "https://api.anthropic.com"

    @property
    def _temperature_extra_body(self) -> dict[str, Any]:
        """Sampling parameters as an extra body payload.

        The SDK removed the ``temperature`` argument from message methods;
        the API itself still accepts the field, so it is merged into the
        request JSON only when a concrete value is configured.

        Returns:
            A dict with ``temperature`` when set, or an empty dict to omit it.
        """
        if isinstance(self.temperature, Omit):
            return {}
        return {"temperature": self.temperature}

    @property
    def tools_list(self) -> list[ToolParam]:
        anthropic_tools = [
            ToolParam(
                name=tool["function"]["name"],
                description=tool["function"]["description"],
                input_schema=tool["function"]["parameters"],
            )
            for tool in RegisteredChibiTools.get_tool_definitions()
        ]
        return anthropic_tools

    @property
    def client(self) -> AsyncClient:
        raise NotImplementedError

    async def _generate_content(
        self,
        model: str,
        system_prompt: str,
        messages: list[MessageParam],
        interface: UserInterface | None = None,
        max_tokens: int | None = None,
    ) -> GeneratedContent:
        """Generate an Anthropic message with empty-response retries.

        When live delta streaming is allowed for the request, the completion
        is requested as a stream and body-text deltas are emitted per chunk
        (thinking deltas are never streamed); otherwise the plain
        non-streaming call is used. The retry latch on the interface makes
        every attempt after the first emitted delta non-streaming.

        Args:
            model: The Anthropic model identifier.
            system_prompt: The system prompt to send.
            messages: The conversation messages.
            interface: The active user interface, if any.
            max_tokens: Optional per-call output-token cap; overrides the
                instance-level value when provided, exact old behavior when None.

        Returns:
            The resolved generation: the aggregated message and whether a
            forced tool_choice was sent on the wire.

        Raises:
            ContextLengthExceededError: When the API reports a context-length
                overflow (HTTP 400/413 with a context-length style message).
            NoResponseError: When every attempt returns an empty response.
        """
        system_blocks = [
            TextBlockParam(
                text=system_prompt,
                type="text",
                cache_control=CacheControlEphemeralParam(type="ephemeral"),
            )
        ]
        # Forced choice for the agent loop (optimisation only). The guard in
        # anthropic_forced_tool_choice drops the forced choice when legacy
        # thinking.type="enabled" is present — that combination is a hard 400
        # ("Thinking may not be enabled when tool_choice forces tool use",
        # recon C5, VERIFIED live); adaptive thinking plus a forced choice is
        # accepted. Thinking is requested by default (budget 10000); setting
        # ANTHROPIC_THINKING_BUDGET=0 omits the parameter entirely (pinned by
        # test).
        # Documentary, UNVERIFIED live (the recon probe hit a 402
        # balance error): MiniMax on the Anthropic-compatible endpoint
        # (api.minimax.io/anthropic) is reported to ignore the forced choice
        # and answer in plain text — Minimax shares this loop through
        # AnthropicFriendlyProvider, so if that report is real, its forced
        # requests fall through to the validator like any other prose ending.
        # Never build behaviour on that report.
        thinking, guard_thinking = _anthropic_thinking_wire_value(
            budget_tokens=gpt_settings.anthropic_thinking_budget,
            max_tokens=max_tokens,
            default_max_tokens=self.max_tokens,
        )
        if guard_thinking is not None:
            _warn_thinking_temperature_conflict(self._temperature_extra_body.get("temperature"))
        tool_choice = anthropic_forced_tool_choice(interface=interface, thinking=guard_thinking)
        # The Anthropic SDK's tool_choice default is `omit`: an explicit None
        # would be serialized as null and rejected, so None maps to omit.
        wire_tool_choice: ToolChoiceAnyParam | Omit = (
            cast("ToolChoiceAnyParam", tool_choice) if tool_choice is not None else anthropic_omit
        )
        forced_tool_choice_sent = wire_tool_choice is not anthropic_omit
        for attempt in range(gpt_settings.retries):
            try:
                if delta_streaming_allowed(interface):
                    response_message: AnthropicMessage = await self._stream_generate_content(
                        model=model,
                        system=system_blocks,
                        messages=messages,
                        interface=interface,
                        max_tokens=max_tokens,
                        tool_choice=wire_tool_choice,
                        thinking=thinking,
                    )
                else:
                    response_message = await self.client.messages.create(
                        model=model,
                        max_tokens=max_tokens if max_tokens is not None else self.max_tokens,
                        extra_body=self._temperature_extra_body,
                        timeout=self.timeout,
                        tools=offered_tools(
                            tools=self.tools_list, interface=interface, name_of=lambda tool: tool["name"]
                        ),
                        tool_choice=wire_tool_choice,
                        thinking=thinking,
                        system=system_blocks,
                        messages=messages,
                    )
            except AnthropicBadRequestError as err:
                detail = str(err.body) if err.body is not None else str(err)
                if is_context_overflow_signal(status_code=err.status_code, detail=detail):
                    raise ContextLengthExceededError(provider=self.name, model=model, detail=detail) from err
                raise

            if response_message.content and len(response_message.content) > 0:
                return GeneratedContent(message=response_message, forced_tool_choice_sent=forced_tool_choice_sent)

            delay = gpt_settings.backoff_factor * (2**attempt)
            jitter = delay * random.uniform(0.1, 0.5)
            total_delay = delay + jitter

            logger.warning(
                f"Attempt #{attempt + 1}. Unexpected (empty) response received. Retrying in {total_delay} seconds..."
            )
            await sleep(total_delay)
        raise NoResponseError(provider=self.name, model=model, detail="Unexpected (empty) response received")

    async def _stream_generate_content(
        self,
        model: str,
        system: list[TextBlockParam],
        messages: list[MessageParam],
        interface: UserInterface | None,
        max_tokens: int | None = None,
        tool_choice: ToolChoiceAnyParam | Omit = anthropic_omit,
        thinking: ThinkingConfigParam | Omit = anthropic_omit,
    ) -> AnthropicMessage:
        """Request a streamed Anthropic completion and return the final message.

        Emits one live delta per non-empty text delta via the interface until
        the earliest tool-use block signal in the stream; thinking deltas are
        accumulated by the SDK and never streamed. The streamed
        ``input_json_delta`` fragments of the first ``say`` tool call are
        decoded as well, so the answer of a turn that ends through ``say``
        reaches the client live instead of only in the result frame. The
        stream is always closed explicitly, also on cancellation.

        Args:
            model: The Anthropic model identifier.
            system: The system prompt blocks.
            messages: The conversation messages.
            interface: The active user interface, if any.
            max_tokens: Optional per-call output-token cap; overrides the
                instance-level value when provided, exact old behavior when None.
            tool_choice: Optional protocol-level forced tool choice (the
                forced-choice optimisation; omit/None keeps the default
                "auto" behaviour). Computed once by ``_generate_content``
                through ``anthropic_forced_tool_choice``.
            thinking: The resolved thinking configuration (the SDK omit
                sentinel keeps the parameter off the wire). Computed once by
                ``_generate_content`` from ``anthropic_thinking_budget``.

        Returns:
            The final aggregated Anthropic message.
        """
        offered = offered_tools(tools=self.tools_list, interface=interface, name_of=lambda tool: tool["name"])
        async with (
            AckSentinelStreamSession(interface) as deltas,
            self.client.messages.stream(
                model=model,
                max_tokens=max_tokens if max_tokens is not None else self.max_tokens,
                extra_body=self._temperature_extra_body,
                timeout=self.timeout,
                tools=offered,
                tool_choice=tool_choice,
                thinking=thinking,
                system=system,
                messages=messages,
            ) as stream,
        ):
            tool_call_signal = False
            say_answer = SayAnswerDeltaStreamer()
            call_names: dict[int, str] = {}
            call_arguments: dict[int, str] = {}
            async for event in stream:
                if event.type == "content_block_start":
                    if isinstance(event.content_block, ToolUseBlock):
                        tool_call_signal = True
                        call_names[event.index] = event.content_block.name
                        call_arguments.setdefault(event.index, "")
                elif event.type == "content_block_delta":
                    if isinstance(event.delta, TextDelta) and event.delta.text and not tool_call_signal:
                        await deltas.emit(event.delta.text)
                    elif isinstance(event.delta, InputJSONDelta):
                        accumulated = call_arguments.get(event.index, "") + event.delta.partial_json
                        call_arguments[event.index] = accumulated
                        say_answer_delta = say_answer.update(
                            tool_name=call_names.get(event.index),
                            raw_arguments=accumulated,
                            index=event.index,
                        )
                        if say_answer_delta:
                            await deltas.emit(say_answer_delta)
            return await stream.get_final_message()

    @retry(
        stop=stop_after_attempt(4),
        wait=wait_exponential(multiplier=20, min=30, max=180),
        retry=retry_if_exception_type(
            (ConnectionError, AnthropicAPIConnectionError, AnthropicRateLimitError, AnthropicInternalServerError)
        ),
        reraise=True,
    )
    async def get_chat_response(
        self,
        messages: list[Message],
        user: User,
        caller_storage_id: int,
        caller_thread_id: int,
        model: str | None = None,
        system_prompt: str = gpt_settings.assistant_prompt,
        interface: UserInterface | None = None,
        track_prompt_size: bool = False,
        max_tokens: int | None = None,
        tool_interface: UserInterface | None = None,
    ) -> tuple[ChatResponseSchema, list[Message]]:
        model = model or self.default_model

        history_size = len(messages)
        conversation_mirror = list(messages)
        initial_messages = [msg.to_anthropic() for msg in messages]

        if len(initial_messages) >= 2:
            initial_messages[-2]["content"][0]["cache_control"] = {"type": "ephemeral"}  # type: ignore

        # The volatile context note travels on the last converted user message,
        # never on a Message object and never in the system payload. The
        # converted structures are fresh, call-owned objects; a tenacity retry
        # re-converts from the (never-mutated) Message list, so no attempt can
        # inherit a previous attempt's note.
        attach_context_note(
            initial_messages,
            collect_volatile_context_note(user_id=user.id, interface=interface, conversation_messages=messages),
        )
        chat_response, _ = await self._get_chat_completion_response(
            messages=initial_messages.copy(),
            user=user,
            model=model,
            system_prompt=system_prompt,
            interface=interface,
            conversation_messages=conversation_mirror,
            track_prompt_size=track_prompt_size,
            caller_storage_id=caller_storage_id,
            caller_thread_id=caller_thread_id,
            max_tokens=max_tokens,
            tool_interface=tool_interface,
        )
        # Every loop iteration mirrors the messages it wants persisted into
        # the call-owned mirror copy (including normalized terminal messages
        # with their visibility), so the mirror's delta is the persisted
        # form of the turn and the caller's list is never mutated.
        new_messages = conversation_mirror[history_size:]
        return (chat_response, new_messages)

    async def _get_chat_completion_response(
        self,
        messages: list[MessageParam],
        model: str,
        user: User,
        caller_storage_id: int,
        caller_thread_id: int,
        system_prompt: str = gpt_settings.assistant_prompt,
        interface: UserInterface | None = None,
        conversation_messages: list[Message] | None = None,
        track_prompt_size: bool = False,
        max_tokens: int | None = None,
        repair_used: bool = False,
        tool_interface: UserInterface | None = None,
    ) -> tuple[ChatResponseSchema, list[MessageParam]]:
        prepared_system_prompt = await prepare_system_prompt(
            base_system_prompt=system_prompt,
            user_id=user.id,
            interface=interface,
            conversation_messages=conversation_messages,
            thread_id=caller_thread_id,
        )
        forced_content = await self._generate_content(
            model=model,
            system_prompt=prepared_system_prompt,
            messages=messages,
            interface=interface,
            max_tokens=max_tokens,
        )
        response_message = forced_content.message
        usage = get_usage_from_anthropic_response(response_message=response_message)
        if track_prompt_size:
            UsageCacheStore().store(
                user_id=user.id,
                thread_id=interface.thread_id if interface else 0,
                usage=usage,
                provider=self.name,
            )
            await context_measurement.persist_measured_usage(
                user_id=user.id,
                thread_id=interface.thread_id if interface else 0,
                usage=usage,
                provider=self.name,
                model=model,
                message_count=len(conversation_messages) if conversation_messages is not None else None,
            )

        if application_settings.is_influx_configured:
            MetricsService.send_usage_metrics(metric=usage, user=user, model=model, provider=self.name)

        tool_call_parts = [part for part in response_message.content if isinstance(part, ToolUseBlock)]
        if not tool_call_parts:
            if forced_choice_applicable(interface=interface) and forced_content.forced_tool_choice_sent:
                # A forced request answered with prose: the force was ignored.
                log_forced_choice_outcome(model=model, provider_name=self.name, interface=interface, outcome="ignored")
            assistant_message = AssistantMessageParam(
                role="assistant",
                content=[content.model_dump() for content in response_message.content],  # type: ignore
            )
            messages.append(assistant_message)
            if conversation_messages is not None:
                conversation_messages.append(Message.from_anthropic(assistant_message))
            answer = None
            for block in response_message.content:
                if answer := getattr(block, "text", None):
                    break

            thinking_text = next(
                (block.thinking for block in response_message.content if isinstance(block, ThinkingBlock)), None
            )
            if thinking_text:
                await send_llm_thoughts(thoughts=thinking_text, interface=interface)
                logger.log("THINK", thinking_text)

            # The validator judges the raw text, before the legacy "no data"
            # fallback: an empty ending must cost a repair round-trip, never
            # pass silently under a placeholder string.
            verdict = evaluate_turn_end(
                interface=interface,
                answer=answer or "",
                ended_by_terminal_call=False,
                terminal_tool_name=None,
                conversation=conversation_messages or [],
            )
            if verdict.outcome == "misuse":
                return await resolve_turn_end_misuse(
                    verdict=verdict,
                    model=model,
                    provider_name=self.name,
                    interface=interface,
                    repair_used=repair_used,
                    append_nudge=lambda nudge_text: append_repair_nudge(
                        nudge_text=nudge_text,
                        messages=messages,
                        conversation_messages=conversation_messages,
                        to_wire=lambda text: UserMessageParam(
                            role="user", content=[TextBlockParam(type="text", text=text)]
                        ),
                    ),
                    reissue=lambda retried: self._get_chat_completion_response(
                        messages=messages,
                        model=model,
                        user=user,
                        system_prompt=system_prompt,
                        interface=interface,
                        conversation_messages=conversation_messages,
                        track_prompt_size=track_prompt_size,
                        caller_storage_id=caller_storage_id,
                        caller_thread_id=caller_thread_id,
                        max_tokens=max_tokens,
                        repair_used=retried,
                        tool_interface=tool_interface,
                    ),
                )
            if verdict.misuse is not None:
                log_turn_misuse(
                    model=model,
                    provider_name=self.name,
                    interface=interface,
                    kind=verdict.misuse,
                    action="degraded_visible",
                )
            elif repair_used:
                log_turn_misuse(
                    model=model, provider_name=self.name, interface=interface, kind=None, action="recovered"
                )
            return ChatResponseSchema(
                answer=answer or "no data",
                provider=self.name,
                model=model,
                usage=usage,
            ), messages

        # Tool calls handling
        logger.log("CALL", f"{model} requested the call of {len(tool_call_parts)} tools.")
        thoughts_part: TextBlock | None = next(
            (part for part in response_message.content if isinstance(part, TextBlock)), None
        )

        thinking_text = next(
            (part.thinking for part in response_message.content if isinstance(part, ThinkingBlock)), None
        )
        resolved_thoughts = thinking_text or (thoughts_part.text if thoughts_part else "")
        if resolved_thoughts:
            await send_llm_thoughts(thoughts=resolved_thoughts, interface=interface)

        logger.log("THINK", f"{model}: {resolved_thoughts or 'No thoughts'}. {get_usage_msg(usage=usage)}")

        calls = [
            ToolCallSchema(
                tool_name=tool_call_part.name,
                args=tool_call_part.input,
            )
            for tool_call_part in tool_call_parts
        ]

        # Terminal tools (say / ack_silently) end the turn: they are never
        # dispatched and never receive a tool result — a result would send
        # the turn back to the model and reproduce the infinite ack loop
        # (design §3.2, recon C7). The branch sits between the parsed-calls
        # comprehension and the call_functions invocation on purpose.
        terminal_calls, work_calls = partition_terminal_calls(calls)
        if terminal_calls:
            if work_calls:
                # A backend ignored the parallel-tool-use ban and emitted a
                # terminal call alongside work calls: run the work calls,
                # drop the terminal entries and let the model terminate
                # cleanly on a later step (design §3.2, mixed-message case).
                logger.warning(
                    f"{model} emitted a terminal call ({terminal_calls[0].tool_name}) together with "
                    f"{len(work_calls)} work call(s); folding the terminal text and continuing the turn."
                )
                folded_thoughts = fold_terminal_calls_into_thoughts(
                    thoughts=thoughts_part.text if thoughts_part else "", terminal_calls=terminal_calls
                )
                if thoughts_part is not None:
                    thoughts_part = TextBlock(type="text", text=folded_thoughts)
                tool_call_parts = [
                    tool_call_part
                    for tool_call_part in tool_call_parts
                    if tool_call_part.name not in TERMINAL_TOOL_NAMES
                ]
                calls = work_calls
            else:
                plan = plan_terminal_turn(
                    terminal_calls=terminal_calls,
                    thoughts=thoughts_part.text if thoughts_part else "",
                )
                logger.log("CALL", f"{model} called the terminal tool {terminal_calls[0].tool_name}; ending the turn.")
                if forced_choice_applicable(interface=interface) and forced_content.forced_tool_choice_sent:
                    log_forced_choice_outcome(
                        model=model, provider_name=self.name, interface=interface, outcome="honoured"
                    )
                verdict = evaluate_turn_end(
                    interface=interface,
                    answer=plan.answer,
                    ended_by_terminal_call=True,
                    terminal_tool_name=honored_terminal_name(terminal_calls),
                    conversation=conversation_messages or [],
                )
                if verdict.outcome != "misuse" and repair_used:
                    log_turn_misuse(
                        model=model, provider_name=self.name, interface=interface, kind=None, action="recovered"
                    )
                if conversation_messages is not None and plan.message is not None:
                    conversation_messages.append(plan.message)
                if verdict.outcome == "misuse":
                    return await resolve_turn_end_misuse(
                        verdict=verdict,
                        model=model,
                        provider_name=self.name,
                        interface=interface,
                        repair_used=repair_used,
                        append_nudge=lambda nudge_text: append_repair_nudge(
                            nudge_text=nudge_text,
                            messages=messages,
                            conversation_messages=conversation_messages,
                            to_wire=lambda text: UserMessageParam(
                                role="user", content=[TextBlockParam(type="text", text=text)]
                            ),
                        ),
                        reissue=lambda retried: self._get_chat_completion_response(
                            messages=messages,
                            model=model,
                            user=user,
                            system_prompt=system_prompt,
                            interface=interface,
                            conversation_messages=conversation_messages,
                            track_prompt_size=track_prompt_size,
                            caller_storage_id=caller_storage_id,
                            caller_thread_id=caller_thread_id,
                            max_tokens=max_tokens,
                            repair_used=retried,
                            tool_interface=tool_interface,
                        ),
                    )
                return ChatResponseSchema(
                    answer=plan.answer, provider=self.name, model=model, usage=usage, visibility=plan.visibility
                ), messages

        results = await self.call_functions(
            calls=calls,
            caller_model=model,
            caller_provider=self.name,
            user_id=user.id,
            interface=interface,
            caller_storage_id=caller_storage_id,
            caller_thread_id=caller_thread_id,
            tool_interface=tool_interface,
        )

        for tool_call_part, result in zip(tool_call_parts, results):
            # model_dump() keeps the wire blocks byte-identical; the cast turns
            # the untyped dict into the TypedDict the message param requires
            # (AGENTS.md forbids `# type: ignore` for new code).
            thinking_blocks = [
                cast(ContentBlockParam, part.model_dump())
                for part in response_message.content
                if isinstance(part, (ThinkingBlock, RedactedThinkingBlock))
            ]
            text_blocks = [cast(ContentBlockParam, thoughts_part.model_dump())] if thoughts_part is not None else []
            tool_call_message = AssistantMessageParam(
                role="assistant",
                content=thinking_blocks + text_blocks + [cast(ContentBlockParam, tool_call_part.model_dump())],
            )

            tool_result_message = UserMessageParam(
                role="user",
                content=[
                    ToolResultBlockParam(
                        type="tool_result",
                        tool_use_id=tool_call_part.id,
                        content=result.model_dump_json(),
                    )
                ],
            )
            messages.append(tool_call_message)
            messages.append(tool_result_message)
            if conversation_messages is not None:
                conversation_messages.append(Message.from_anthropic(tool_call_message))
                conversation_messages.append(Message.from_anthropic(tool_result_message))

        logger.log("CALL", "All the function results have been obtained. Returning them to the LLM...")
        if conversation_messages is not None:
            # In-loop budget check: the request about to be re-sent has grown
            # with the tool traffic above. The mask is computed over the
            # Message mirror; the same mask filters BOTH lists and the
            # filtered mirror is passed into the recursion, so the mirror
            # stays in lockstep with the request list on every later check
            # of the turn.
            keep_mask = await enforce_in_loop_budget(
                provider=self,
                model=model,
                storage_id=caller_storage_id,
                thread_id=caller_thread_id,
                conversation_messages=conversation_messages,
            )
            if not all(keep_mask):
                messages = [item for index, item in enumerate(messages) if keep_mask[index]]
                conversation_messages = [msg for msg, keep in zip(conversation_messages, keep_mask) if keep]
        return await self._get_chat_completion_response(
            messages=messages,
            model=model,
            user=user,
            system_prompt=system_prompt,
            interface=interface,
            conversation_messages=conversation_messages,
            track_prompt_size=track_prompt_size,
            caller_storage_id=caller_storage_id,
            caller_thread_id=caller_thread_id,
            max_tokens=max_tokens,
            repair_used=repair_used,
            tool_interface=tool_interface,
        )

    async def moderate_command(self, cmd: str, model: str | None = None) -> ModeratorsAnswer:
        moderator_model = model or self.default_moderation_model or self.default_model
        messages = [Message(role="user", content=cmd).to_anthropic()]
        moderator_prompt = (
            MODERATOR_PROMPT + "\n**HARD RULE:** call the print_moderator_verdict tool to provide your verdict"
        )

        response_message: AnthropicMessage = await self.client.messages.create(
            model=moderator_model,
            max_tokens=1024,
            extra_body={"temperature": 0.1},
            timeout=self.timeout,
            system=[
                TextBlockParam(
                    text=moderator_prompt,
                    type="text",
                )
            ],
            tools=[
                ToolParam(
                    name="print_moderator_verdict",
                    description="Provide moderator's verdict via calling this tool.",
                    input_schema=InputSchemaTyped(
                        type="object",
                        properties={
                            "verdict": {"type": "string"},
                            "status": {"type": "string", "default": "ok"},
                            "reason": {"type": "string"},
                        },
                        required=["verdict"],
                    ),
                )
            ],
            tool_choice=ToolChoiceToolParam(type="tool", name="print_moderator_verdict"),
            messages=messages,
        )
        if not response_message.content:
            return ModeratorsAnswer(status="error", verdict="declined", reason="no response from moderator received")
        usage = get_usage_from_anthropic_response(response_message=response_message)

        if application_settings.is_influx_configured:
            MetricsService.send_usage_metrics(metric=usage, model=moderator_model, provider=self.name)
        tool_call: ToolUseBlock | None = next(
            (part for part in response_message.content if isinstance(part, ToolUseBlock)), None
        )

        if tool_call is not None:
            answer = tool_call.input
            try:
                return ModeratorsAnswer.model_validate(answer, extra="ignore")
            except Exception as e:
                msg = f"Error parsing moderator's response: {answer}. Error: {e}"
                logger.error(msg)
                return ModeratorsAnswer(verdict="declined", reason=msg, status="error")

        # Fallback: some models (e.g. MiniMax M2.7/M3 on the Anthropic-compatible API) ignore the
        # forced tool_choice and reply with plain text instead of a tool_use block. The moderator
        # prompt already instructs the model to emit a JSON verdict as plain text, so we parse it.
        text_part: TextBlock | None = next(
            (part for part in response_message.content if isinstance(part, TextBlock)), None
        )
        if text_part is None or not text_part.text.strip():
            return ModeratorsAnswer(status="error", verdict="declined", reason="no response from moderator received")

        raw_text = text_part.text.strip()
        match = re.search(r"\{.*\}", raw_text, re.DOTALL)
        if match is None:
            msg = f"Moderator returned no tool call and no JSON verdict. Raw: {raw_text[:200]}"
            logger.error(msg)
            return ModeratorsAnswer(verdict="declined", reason=msg, status="error")

        try:
            parsed = json.loads(match.group(0))
            return ModeratorsAnswer.model_validate(parsed, extra="ignore")
        except Exception as e:
            msg = f"Error parsing moderator's text verdict: {raw_text[:200]}. Error: {e}"
            logger.error(msg)
            return ModeratorsAnswer(verdict="declined", reason=msg, status="error")

    async def get_available_models(
        self, image_generation: bool = False, video_generation: bool = False
    ) -> list[ModelChangeSchema] | None:
        """Enumerate the models exposed by the provider.

        Args:
            image_generation: When True, only image-generation models are returned.
            video_generation: When True, only video-generation models are returned.

        Returns:
            A list of models, or ``None`` when the fetch failed (network
            error, API error, unparsable response). An empty list means the
            fetch succeeded but the provider exposes no matching models.
        """
        if image_generation or video_generation:
            return []

        try:
            response = await self._request(method="GET", url=urljoin(self.base_url, "v1/models"))
        except Exception as e:
            logger.error(f"Failed to get available models for provider {self.name} due to exception: {e}")
            return None

        response_data = response.json().get("data", [])
        all_models = [
            ModelChangeSchema(
                provider=self.name,
                name=model.get("id"),
                display_name=model.get("display_name") or model.get("id"),
                image_generation=False,
                video_generation=False,
            )
            for model in response_data
            if model.get("id") and (model.get("type") == "model" or model.get("object") == "model")
        ]
        return self.filter_and_return_list_of_models(
            models=all_models, image_generation=image_generation, video_generation=video_generation
        )
