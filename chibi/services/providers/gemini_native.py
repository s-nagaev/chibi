import asyncio
import io
import json
import math
import random
import wave
from asyncio import sleep
from collections.abc import AsyncGenerator
from contextlib import aclosing
from copy import copy
from io import BytesIO
from typing import Any, cast
from uuid import uuid4

import aiohttp
import httpx
import httpx2
from google.genai.client import AsyncClient, Client
from google.genai.errors import APIError
from google.genai.errors import ServerError as GeminiServerError
from google.genai.types import (
    Candidate,
    Content,
    ContentDict,
    ContentListUnion,
    ContentListUnionDict,
    FunctionCallDict,
    FunctionCallingConfig,
    FunctionDeclaration,
    FunctionResponseDict,
    GenerateContentConfig,
    GenerateContentResponse,
    GenerateContentResponseUsageMetadata,
    GenerateImagesConfig,
    GenerateImagesResponse,
    HttpOptions,
    Image,
    ImageConfig,
    Part,
    PartDict,
    PrebuiltVoiceConfig,
    Schema,
    SpeechConfig,
    Tool,
    ToolConfig,
    VoiceConfig,
)
from loguru import logger
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from chibi.config import application_settings, gpt_settings
from chibi.constants import get_google_model_capabilities
from chibi.exceptions import (
    ContextLengthExceededError,
    NoResponseError,
    NotAuthorizedError,
    ServiceRateLimitError,
    ServiceResponseError,
)
from chibi.interfaces.interface import UserInterface
from chibi.models import Message, User
from chibi.schemas.app import ChatResponseSchema, ModelChangeSchema, ModeratorsAnswer, VisionResultSchema
from chibi.services import context_measurement
from chibi.services.context_note import attach_context_note
from chibi.services.image_capabilities import ImageGenParams, get_capability, resolve_image_params
from chibi.services.metrics import MetricsService
from chibi.services.providers.provider import RestApiFriendlyProvider
from chibi.services.providers.streaming import (
    AckSentinelStreamSession,
    SayAnswerDeltaStreamer,
    delta_streaming_allowed,
)
from chibi.services.providers.terminal_calls import (
    TERMINAL_TOOL_NAMES,
    append_repair_nudge,
    evaluate_turn_end,
    fold_terminal_calls_into_thoughts,
    forced_choice_applicable,
    honored_terminal_name,
    log_forced_choice_outcome,
    log_turn_misuse,
    offered_tools,
    partition_terminal_calls,
    plan_terminal_turn,
    resolve_turn_end_misuse,
)
from chibi.services.providers.tools import RegisteredChibiTools
from chibi.services.providers.tools.constants import MODERATOR_PROMPT
from chibi.services.providers.tools.schemas import ToolCallSchema
from chibi.services.providers.utils import (
    collect_volatile_context_note,
    get_usage_from_google_response,
    get_usage_msg,
    is_context_overflow_signal,
    prepare_system_prompt,
    send_llm_thoughts,
)
from chibi.services.usage_cache import UsageCacheStore
from chibi.services.user import enforce_in_loop_budget


def _fold_system_prompt_into_first_user_message(messages: list[ContentDict], prompt: str) -> bool:
    """Fold the system prompt into the first user message of a Gemini payload.

    Used for Google-family models that support neither a system instruction
    nor tools (Gemma 1-3): the prompt content must still reach the model, so
    it travels as a leading text part of the first real user turn, using the
    same ``{"text": ...}`` part shape every user message already carries.

    The mutation happens in place on the call-owned converted payload. The
    folded message object is shared with the caller's ``initial_messages``
    (the list passed to ``get_chat_response`` is a shallow copy), so the
    persistence filter there (``msg not in initial_messages``) keeps excluding
    it by equality and the folded prompt is never persisted as dialogue
    history. A tenacity retry re-converts from the never-mutated ``Message``
    list, so no attempt can inherit a previous attempt's fold.

    Tool-result turns (user messages carrying a ``function_response`` part)
    are skipped: a text part inside a function-response content is not a
    shape the API accepts. If the payload contains no usable user message at
    all, the prompt is dropped for the turn and a warning is logged.

    Args:
        messages: The converted Gemini payload (list of ContentDicts).
        prompt: The prepared system prompt text to fold in.

    Returns:
        True when the prompt was folded into a user message, False when no
        usable user message exists.
    """
    for message in messages:
        if message.get("role") != "user":
            continue
        parts = message.get("parts")
        if parts is None:
            parts = []
        if any(part.get("function_response") is not None for part in parts):
            continue
        parts.insert(0, PartDict(text=prompt))
        message["parts"] = parts
        return True
    logger.warning(
        "The model supports no system instruction, but the payload carries no "
        "user message to fold the system prompt into. The prompt is dropped "
        "for this request."
    )
    return False


def ensure_declaration_parameters(tools: list[Tool]) -> list[Tool]:
    """Guarantee every function declaration carries an explicit parameters object.

    Defensive, per recon C4: the "silent no-call when ``parameters`` is
    omitted" observation did NOT reproduce on the live re-run (downgraded to
    NOT REPRODUCED/UNVERIFIED), so this is verified-harmless defensiveness,
    not a measured failure mode. Every forced declaration always sends
    ``parameters={"type": "OBJECT", "properties": {}}``. The ``Tool`` objects
    come fresh from the ``tools_list`` property on every access, so mutating
    them here never touches shared state.

    Args:
        tools: Gemini Tool objects, each holding function declarations.

    Returns:
        The same list, with every declaration's parameters guaranteed set.
    """
    for tool in tools:
        for declaration in tool.function_declarations or []:
            if declaration.parameters is None:
                declaration.parameters = Schema(type="OBJECT", properties={})
    return tools


def _gemini_tool_name(tool: Tool) -> str:
    """Return the function name of a single-declaration Gemini tool.

    Args:
        tool: The Gemini Tool object (one declaration per tool, as built by
            ``tools_list``).

    Returns:
        The declaration's function name.
    """
    declarations = tool.function_declarations or []
    return str(declarations[0].name)


_GEMINI_UNSUPPORTED_SCHEMA_KEYWORDS: frozenset[str] = frozenset(
    {"$schema", "allOf", "not", "const", "examples", "discriminator"}
)
_stripped_keywords_logged: set[str] = set()


def _normalize_schema_for_gemini(schema: Any) -> Any:
    """Recursively normalize an OpenAI/MCP-style JSON Schema for google-genai ``Schema``.

    google-genai's ``Schema`` model follows strict OpenAPI with ``extra='forbid'``:
    it accepts ``anyOf`` but has no ``oneOf`` field, and JSON-Schema-only keywords
    such as ``allOf`` or ``discriminator`` are rejected as extra fields. ``oneOf``
    branches are semantically interchangeable with ``anyOf`` for tool-calling
    purposes, so they are mapped to ``anyOf``. Keywords with no OpenAPI equivalent
    are dropped; each keyword type is reported once at debug level. The recursion
    walks every dict and list value, which covers ``properties``, ``items``,
    ``anyOf``/``oneOf`` branches and ``$defs``/``definitions`` without special-casing.

    Args:
        schema: A JSON-Schema (sub)schema as decoded JSON data.

    Returns:
        A new normalized structure. The input is never mutated.
    """
    if isinstance(schema, dict):
        normalized: dict[str, Any] = {}
        for key, value in schema.items():
            if key == "oneOf":
                normalized["anyOf"] = _normalize_schema_for_gemini(value)
            elif key in _GEMINI_UNSUPPORTED_SCHEMA_KEYWORDS:
                if key not in _stripped_keywords_logged:
                    _stripped_keywords_logged.add(key)
                    logger.debug(f"Dropped JSON-Schema keyword '{key}': no google-genai Schema equivalent.")
            else:
                normalized[key] = _normalize_schema_for_gemini(value)
        return normalized
    if isinstance(schema, list):
        return [_normalize_schema_for_gemini(item) for item in schema]
    return schema


class Gemini(RestApiFriendlyProvider):
    api_key = gpt_settings.gemini_key
    chat_ready = True
    tts_ready = True
    stt_ready = True
    image_generation_ready = True
    moderation_ready = True
    vision_ready = True
    ocr_ready = True
    image_to_image_ready = True

    name = "Gemini"
    model_name_keywords = ["gemini", "gemma"]
    model_name_keywords_exclude = [
        "robotics",
        "computer",
        "audio",
        "stt",
        "image",
        "vision",
        "tts",
        "embedding",
        "2.0",
        "1.5",
    ]

    default_model = "models/gemini-3.8-flash"
    default_image_model = "models/imagen-4.0-fast-generate-001"
    default_tts_voice = "Kore"
    default_tts_model = "models/gemini-3.5-transcribe"
    default_stt_model = "models/gemini-3.8-flash"
    default_moderation_model = "models/gemini-3.5-flash-lite"
    default_vision_model = "models/gemini-3.8-flash"
    default_ocr_model = "models/gemini-3.8-flash"

    frequency_penalty: float | None = gpt_settings.frequency_penalty
    max_tokens: int = gpt_settings.max_tokens
    presence_penalty: float | None = gpt_settings.presence_penalty
    temperature: float = gpt_settings.temperature

    def __init__(self, token: str) -> None:
        super().__init__(token=token)

    @property
    def client_http_options(self) -> HttpOptions:
        """Build client-level HTTP options for every ``Client(...)`` constructor.

        The SDK's default ``v1`` API version applies. A configured
        ``httpx2.AsyncClient`` is injected so the proxy, timeout and
        transport-retry settings from ``gpt_settings`` keep applying (the SDK
        resolves the backend from the injected client's MRO and uses it as-is).
        A fresh client is built on every access: an httpx2 client is stateful
        and cannot be reused after its context manager has closed it.

        Returns:
            Fresh ``HttpOptions`` carrying a new ``httpx2.AsyncClient``.
        """
        return HttpOptions(httpx_async_client=self.get_async_httpx2_client())

    @property
    def tools_list(self) -> list[Tool]:
        """Convert our tools format to Google's Tool format.

        Every tool declaration is converted in isolation: a tool whose schema
        cannot be normalized into a google-genai ``FunctionDeclaration`` is
        skipped with a warning instead of aborting the whole tools list, so
        one exotic MCP server cannot take the entire provider down.

        Returns:
            Tools list in Google's Tool format.
        """
        google_tools = []
        for tool in RegisteredChibiTools.get_tool_definitions():
            tool_name = str(tool["function"]["name"])
            try:
                google_tool = Tool(
                    function_declarations=[
                        FunctionDeclaration(
                            name=tool_name,
                            description=str(tool["function"]["description"]),
                            parameters=_normalize_schema_for_gemini(tool["function"]["parameters"]),
                        )
                    ]
                )
            except Exception as e:
                logger.warning(
                    f"Skipping tool {tool_name}: its schema is not convertible to a Gemini "
                    f"FunctionDeclaration due to exception: {e}. The tool will not be offered "
                    f"to Gemini models."
                )
                continue
            google_tools.append(google_tool)
        return google_tools

    def _get_text(self, response: GenerateContentResponse) -> str | None:
        if not response.candidates or not response.candidates[0].content or not response.candidates[0].content.parts:
            return None
        text = ""
        for part in response.candidates[0].content.parts:
            if part.text is not None and not part.thought:
                text += part.text
        return text if text != "" else None

    def _get_thought_signature(self, response: GenerateContentResponse) -> bytes | None:
        if not response.candidates:
            return None
        first_candidate = response.candidates[0]
        if not first_candidate.content or not first_candidate.content.parts:
            return None
        for part in first_candidate.content.parts:
            if signature := part.thought_signature:
                return signature
        return None

    def _get_retry_delay(self, response: Any) -> float | None:
        if not isinstance(response, dict):
            logger.warning(
                f"The Gemini API error response data is not a dict. Skipping getting retry delay. "
                f"Response type: {type(response)}. Response: {response}"
            )
            return None
        per_day_quota: bool = False
        retry_delay = None
        details = response.get("error", {}).get("details", [])
        if not details:
            logger.warning(
                f"The Gemini API error response data does not contain details section. Skipping getting retry delay. "
                f"Response: {response}"
            )
            return None

        for item in details:
            detail_type = item.get("@type", "")

            if "QuotaFailure" in detail_type:
                violations = item.get("violations", [])
                for v in violations:
                    if "PerDay" in v.get("quotaId", ""):
                        per_day_quota = True
                        break

            elif "RetryInfo" in detail_type:
                delay_str = item.get("retryDelay", "")
                if delay_str and delay_str.endswith("s"):
                    try:
                        val = float(delay_str[:-1])
                        retry_delay = math.ceil(val) + 1
                    except ValueError:
                        retry_delay = None
        if per_day_quota:
            logger.warning("Ooops! Seems we have reached Daily Quota for Gemini API.")
            return None
        return retry_delay

    async def _generate_content(
        self,
        model: str,
        contents: ContentListUnion | ContentListUnionDict,
        config: GenerateContentConfig,
        retry_server_errors: bool = False,
        interface: UserInterface | None = None,
    ) -> GenerateContentResponse:
        """Generate Gemini content with empty-response retries.

        When live delta streaming is allowed for the request, the completion
        is requested as a stream (inside the same client context) and
        body-text deltas are emitted per chunk; thought parts are never
        streamed. The retry latch on the interface makes every attempt after
        the first emitted delta non-streaming.

        Args:
            model: The Gemini model identifier.
            contents: The conversation contents.
            config: The generation config.
            retry_server_errors: When True, transient 5xx API errors are
                re-raised raw so the tenacity decorator on the chat path can
                retry them.
            interface: The active user interface, if any.

        Returns:
            The final aggregated Gemini response.

        Raises:
            ContextLengthExceededError: When the API reports a context-length
                overflow (HTTP 400 with a context-length style message).
            NotAuthorizedError: When the API rejects the credentials.
            ServiceRateLimitError: When the API reports a per-day quota
                exhaustion.
            ServiceResponseError: When the API reports another error.
            NoResponseError: When every attempt returns an empty response.
        """
        for attempt in range(gpt_settings.retries):
            try:
                async with Client(api_key=gpt_settings.gemini_key, http_options=self.client_http_options).aio as client:
                    if delta_streaming_allowed(interface):
                        response: GenerateContentResponse = await self._generate_content_streamed(
                            client=client,
                            model=model,
                            contents=contents,
                            config=config,
                            interface=interface,
                        )
                    else:
                        response = await client.models.generate_content(
                            model=model,
                            contents=contents,
                            config=config,
                        )
                answer = self._get_text(response)
                if answer is not None or response.function_calls:
                    return response
                if answer is None and response.model_version == self.default_tts_model:
                    return response
            except APIError as err:
                logger.error(f"Gemini API error: {err.message}")

                if err.code == 429:
                    retry_delay = self._get_retry_delay(err.details)
                    if not retry_delay:
                        raise ServiceRateLimitError(provider=self.name, model=model, detail=err.details)
                    await asyncio.sleep(retry_delay + random.uniform(0.5, 2.5))
                    continue

                elif err.code == 403:
                    raise NotAuthorizedError(provider=self.name, model=model, detail=err.details)

                elif err.code == 400 and is_context_overflow_signal(
                    status_code=err.code, detail=err.details or err.message
                ):
                    raise ContextLengthExceededError(
                        provider=self.name, model=model, detail=err.message or str(err.details)
                    )

                elif retry_server_errors and isinstance(err.code, int) and err.code >= 500:
                    # Transient server error (5xx): re-raise the raw SDK error so the tenacity
                    # decorator on ``get_chat_response`` can retry it with exponential backoff.
                    # Scoped to the chat path (retry_server_errors=True): undecorated callers
                    # (moderation, speech, STT, vision, OCR) keep converting 5xx into
                    # ServiceResponseError, so users still get the specific provider-error
                    # message via ``handle_gpt_exceptions`` instead of the raw SDK exception.
                    raise

                else:
                    raise ServiceResponseError(provider=self.name, model=model, detail=err.details)

            delay = gpt_settings.backoff_factor * (2**attempt)
            jitter = delay * random.uniform(0.1, 0.5)
            total_delay = delay + jitter

            logger.warning(
                f"Attempt #{attempt + 1}. Unexpected (empty) response received. Retrying in {total_delay} seconds..."
            )
            await sleep(total_delay)
        raise NoResponseError(provider=self.name, model=model, detail="Unexpected (empty) response received")

    async def _generate_content_streamed(
        self,
        client: AsyncClient,
        model: str,
        contents: ContentListUnion | ContentListUnionDict,
        config: GenerateContentConfig,
        interface: UserInterface | None,
    ) -> GenerateContentResponse:
        """Stream a Gemini completion inside an open client and aggregate it.

        The ``Client`` context stays open across the whole stream iteration.
        Emits one live delta per non-empty non-thought text part until the
        earliest function-call signal in the stream; thought parts are
        filtered out and never streamed. The text argument of the first
        ``say`` tool call is streamed as well (Gemini delivers a function call
        in a single part, so that answer arrives as one delta), because a turn
        that ends through ``say`` carries its whole visible answer there and
        has no body text left to stream. The chunks are rebuilt into a
        single GenerateContentResponse equivalent to the non-streaming
        response (body text, parallel function calls, thought signature,
        usage metadata and model version included). The stream is always
        closed explicitly, also on cancellation.

        Args:
            client: The open async Gemini client.
            model: The Gemini model identifier.
            contents: The conversation contents.
            config: The generation config.
            interface: The active user interface, if any.

        Returns:
            The aggregated final GenerateContentResponse.

        Raises:
            APIError: When the API request fails mid-stream.
        """
        parts: list[Part] = []
        tool_call_signal = False
        say_answer = SayAnswerDeltaStreamer()
        call_ordinal = 0
        thought_signature: bytes | None = None
        usage_metadata: GenerateContentResponseUsageMetadata | None = None
        model_version: str | None = None
        stream = await client.models.generate_content_stream(
            model=model,
            contents=contents,
            config=config,
        )
        async with (
            AckSentinelStreamSession(interface) as deltas,
            aclosing(cast(AsyncGenerator[GenerateContentResponse, None], stream)) as chunks,
        ):
            async for chunk in chunks:
                if chunk.usage_metadata:
                    usage_metadata = chunk.usage_metadata
                if chunk.model_version:
                    model_version = chunk.model_version
                chunk_parts = self._get_stream_parts(response=chunk)
                for part in chunk_parts:
                    if part.function_call:
                        tool_call_signal = True
                    if signature := part.thought_signature:
                        thought_signature = signature
                    if part.function_call is None and (part.text is None or part.thought):
                        continue
                    parts.append(part)
                    if part.function_call is not None:
                        say_answer_delta = say_answer.update(
                            tool_name=part.function_call.name,
                            raw_arguments=json.dumps(part.function_call.args or {}),
                            index=call_ordinal,
                        )
                        call_ordinal += 1
                        if say_answer_delta:
                            await deltas.emit(say_answer_delta)
                    elif part.text and not tool_call_signal:
                        await deltas.emit(part.text)
        if thought_signature:
            for part in parts:
                if part.function_call and not part.thought_signature:
                    part.thought_signature = thought_signature
        return GenerateContentResponse(
            candidates=[Candidate(content=Content(role="model", parts=parts))],
            usage_metadata=usage_metadata,
            model_version=model_version,
        )

    def _get_stream_parts(self, response: GenerateContentResponse) -> list[Part]:
        """Extract content parts from a stream chunk.

        Args:
            response: A single Gemini stream chunk.

        Returns:
            The parts carried by the chunk's first candidate, or an empty
            list when the chunk carries no parts.
        """
        if not response.candidates or not response.candidates[0].content or not response.candidates[0].content.parts:
            return []
        return list(response.candidates[0].content.parts)

    async def _get_chat_completion_response(
        self,
        messages: list[ContentDict],
        user: User,
        caller_storage_id: int,
        caller_thread_id: int,
        model: str | None = None,
        system_prompt: str = gpt_settings.assistant_prompt,
        interface: UserInterface | None = None,
        conversation_messages: list[Message] | None = None,
        track_prompt_size: bool = False,
        max_tokens: int | None = None,
        repair_used: bool = False,
        system_prompt_folded: bool = False,
        tool_interface: UserInterface | None = None,
    ) -> tuple[ChatResponseSchema, list[ContentDict]]:
        model_name = model or self.default_model

        prepared_system_prompt = await prepare_system_prompt(
            base_system_prompt=system_prompt,
            user_id=user.id,
            interface=interface,
            conversation_messages=conversation_messages,
            thread_id=caller_thread_id,
        )

        if "flash" in model_name and self.temperature > 0.4:
            temperature = 0.4
        else:
            temperature = self.temperature

        capabilities = get_google_model_capabilities(model_name)
        if not capabilities.supports_system_prompt and prepared_system_prompt and not system_prompt_folded:
            system_prompt_folded = _fold_system_prompt_into_first_user_message(
                messages=messages, prompt=prepared_system_prompt
            )
        offered = (
            offered_tools(
                tools=self.tools_list,
                interface=interface,
                name_of=_gemini_tool_name,
            )
            if capabilities.supports_tools
            else None
        )
        tool_config: ToolConfig | None = None
        if forced_choice_applicable(interface=interface) and offered is not None:
            # Forced choice for the agent loop (optimisation only; the
            # turn-end validator is the guarantee). Mode ANY without
            # allowed_function_names is the Gemini analog of OpenAI's
            # "required": the turn may legitimately end via either terminal
            # tool and may still need ordinary work calls first, so the
            # allowed set must not be narrowed to the terminal tools.
            # recon C1 verified mode ANY live (with an allowed-names list;
            # the unrestricted variant follows the same documented mode).
            # Defensive (recon C4): every forced declaration always carries an
            # explicit parameters object — verified harmless live, and the
            # validator keeps treating a 200-OK-with-empty-parts as an
            # R1-class failure regardless.
            ensure_declaration_parameters(tools=offered)
            tool_config = ToolConfig(function_calling_config=FunctionCallingConfig(mode="ANY"))

        generation_config = GenerateContentConfig(
            system_instruction=prepared_system_prompt if capabilities.supports_system_prompt else None,
            temperature=temperature,
            max_output_tokens=max_tokens if max_tokens is not None else self.max_tokens,
            presence_penalty=self.presence_penalty,
            frequency_penalty=self.frequency_penalty,
            tools=offered,
            tool_config=tool_config,
        )

        response: GenerateContentResponse = await self._generate_content(
            model=model_name,
            contents=cast(ContentListUnionDict, messages),
            config=generation_config,
            retry_server_errors=True,
            interface=interface,
        )
        answer = self._get_text(response)
        usage = get_usage_from_google_response(response_message=response)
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
                model=model_name,
                message_count=len(conversation_messages) if conversation_messages is not None else None,
            )
        if application_settings.is_influx_configured:
            MetricsService.send_usage_metrics(metric=usage, model=model_name, provider=self.name, user=user)
        usage_message = get_usage_msg(usage=usage)

        if not response.function_calls:
            if forced_choice_applicable(interface=interface):
                # A forced request answered with prose: the force was ignored.
                log_forced_choice_outcome(
                    model=model_name, provider_name=self.name, interface=interface, outcome="ignored"
                )
            final_message: ContentDict = ContentDict(
                role="model",
                parts=[
                    PartDict(
                        text=answer,
                    )
                ],
            )
            messages.append(final_message)
            if conversation_messages is not None:
                conversation_messages.append(Message.from_google(final_message))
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
                    model=model_name,
                    provider_name=self.name,
                    interface=interface,
                    repair_used=repair_used,
                    append_nudge=lambda nudge_text: append_repair_nudge(
                        nudge_text=nudge_text,
                        messages=messages,
                        conversation_messages=conversation_messages,
                        to_wire=lambda text: ContentDict(role="user", parts=[PartDict(text=text)]),
                    ),
                    reissue=lambda retried: self._get_chat_completion_response(
                        messages=messages,
                        model=model_name,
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
                    model=model_name,
                    provider_name=self.name,
                    interface=interface,
                    kind=verdict.misuse,
                    action="degraded_visible",
                )
            elif repair_used:
                log_turn_misuse(
                    model=model_name, provider_name=self.name, interface=interface, kind=None, action="recovered"
                )
            return ChatResponseSchema(answer=answer, provider=self.name, model=model_name, usage=usage), messages

        # Tool calls handling
        logger.log("CALL", f"{model_name} requested the call of {len(response.function_calls)} tools.")

        if answer:
            await send_llm_thoughts(thoughts=answer, interface=interface)
        logger.log("THINK", f"{model_name}: {answer or 'No thoughts...'}. {usage_message}")

        function_calls = list(response.function_calls)
        calls = [
            ToolCallSchema(
                tool_name=str(function_call.name),
                args=copy(function_call.args),
            )
            for function_call in function_calls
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
                    f"{model_name} emitted a terminal call ({terminal_calls[0].tool_name}) together with "
                    f"{len(work_calls)} work call(s); folding the terminal text and continuing the turn."
                )
                answer = fold_terminal_calls_into_thoughts(thoughts=answer, terminal_calls=terminal_calls)
                function_calls = [
                    function_call
                    for function_call in function_calls
                    if str(function_call.name) not in TERMINAL_TOOL_NAMES
                ]
                calls = work_calls
            else:
                plan = plan_terminal_turn(terminal_calls=terminal_calls, thoughts=answer)
                logger.log(
                    "CALL", f"{model_name} called the terminal tool {terminal_calls[0].tool_name}; ending the turn."
                )
                if forced_choice_applicable(interface=interface):
                    log_forced_choice_outcome(
                        model=model_name, provider_name=self.name, interface=interface, outcome="honoured"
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
                        model=model_name, provider_name=self.name, interface=interface, kind=None, action="recovered"
                    )
                if conversation_messages is not None and plan.message is not None:
                    conversation_messages.append(plan.message)
                if verdict.outcome == "misuse":
                    return await resolve_turn_end_misuse(
                        verdict=verdict,
                        model=model_name,
                        provider_name=self.name,
                        interface=interface,
                        repair_used=repair_used,
                        append_nudge=lambda nudge_text: append_repair_nudge(
                            nudge_text=nudge_text,
                            messages=messages,
                            conversation_messages=conversation_messages,
                            to_wire=lambda text: ContentDict(role="user", parts=[PartDict(text=text)]),
                        ),
                        reissue=lambda retried: self._get_chat_completion_response(
                            messages=messages,
                            model=model_name,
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
                return (
                    ChatResponseSchema(
                        answer=plan.answer,
                        provider=self.name,
                        model=model_name,
                        usage=usage,
                        visibility=plan.visibility,
                    ),
                    messages,
                )

        results = await self.call_functions(
            calls=calls,
            caller_model=model_name,
            caller_provider=self.name,
            user_id=user.id,
            interface=interface,
            caller_storage_id=caller_storage_id,
            caller_thread_id=caller_thread_id,
            tool_interface=tool_interface,
        )

        thought_signature = self._get_thought_signature(response=response)
        if not thought_signature and "gemini-3" in model_name:
            logger.warning(
                f"Could not get thought signature for function call, no response candidates found: "
                f"{response.candidates}."
            )

        for function_call, result in zip(function_calls, results):
            function_call_id = function_call.id or str(uuid4())
            tool_call_message: ContentDict = ContentDict(
                role="model",
                parts=[
                    PartDict(
                        function_call=FunctionCallDict(
                            name=function_call.name, args=function_call.args, id=function_call_id
                        ),
                        thought_signature=thought_signature,
                    ),
                ],
            )

            tool_result_message = ContentDict(
                role="user",
                parts=[
                    PartDict(
                        function_response=FunctionResponseDict(
                            id=function_call_id, name=function_call.name, response=result.model_dump()
                        )
                    ),
                ],
            )

            messages.append(tool_call_message)
            messages.append(tool_result_message)
            if conversation_messages is not None:
                conversation_messages.append(Message.from_google(tool_call_message))
                conversation_messages.append(Message.from_google(tool_result_message))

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
                model=model_name,
                storage_id=caller_storage_id,
                thread_id=caller_thread_id,
                conversation_messages=conversation_messages,
            )
            if not all(keep_mask):
                messages = [item for index, item in enumerate(messages) if keep_mask[index]]
                conversation_messages = [msg for msg, keep in zip(conversation_messages, keep_mask) if keep]
        return await self._get_chat_completion_response(
            messages=messages,
            model=model_name,
            user=user,
            system_prompt=system_prompt,
            interface=interface,
            conversation_messages=conversation_messages,
            track_prompt_size=track_prompt_size,
            caller_storage_id=caller_storage_id,
            caller_thread_id=caller_thread_id,
            max_tokens=max_tokens,
            repair_used=repair_used,
            system_prompt_folded=system_prompt_folded,
            tool_interface=tool_interface,
        )

    @retry(
        stop=stop_after_attempt(4),
        wait=wait_exponential(multiplier=20, min=30, max=180),
        retry=retry_if_exception_type(
            (
                ConnectionError,
                aiohttp.ServerDisconnectedError,
                httpx.TransportError,
                httpx2.TransportError,
                GeminiServerError,
            )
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
        initial_messages = [msg.to_google() for msg in messages]

        # The volatile context note travels on the last converted user message,
        # never on a Message object and never in the system payload. The
        # converted ContentDicts are fresh, call-owned structures; a tenacity
        # retry re-converts from the (never-mutated) Message list, so no
        # attempt can inherit a previous attempt's note.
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
        return chat_response, new_messages

    def _resolve_image_call_params(
        self,
        model: str,
        image_params: ImageGenParams | None,
    ) -> tuple[str | None, str | None]:
        """Resolve per-call image parameters into (image_size, aspect_ratio) for ImageConfig.

        ``None`` per-call params keep the current global behavior exactly: the
        global ``image_size_nano_banana`` (dropped for flash-named models, the
        historical silent-drop rule) and the global ``image_aspect_ratio``. When
        per-call params are provided, a known Nano Banana capability family
        resolves them through the registry: the global settings act as defaults
        for omitted per-call fields, unsupported combinations degrade to the
        closest supported values, and every degradation is logged as a warning
        instead of being silently dropped or raised. Gemini has no quality
        parameter (thinking_level is a separate knob), so an explicitly requested
        quality is ignored with a registry warning. Unknown provider/model pairs
        fall back to the global values with the registry's unknown-model warning,
        never raising.

        Args:
            model: The Nano Banana content-creation model the request targets.
            image_params: Raw per-call overrides, or ``None`` for global behavior.

        Returns:
            An (image_size, aspect_ratio) pair ready for ``ImageConfig``; the
            image size is ``None`` when it must not be sent.
        """
        legacy_image_size = gpt_settings.image_size_nano_banana if "flash" not in model else None
        if image_params is None:
            return legacy_image_size, gpt_settings.image_aspect_ratio
        resolved = resolve_image_params(
            provider=self.name,
            model=model,
            quality=image_params.quality,
            resolution=image_params.resolution,
            aspect=image_params.aspect if image_params.aspect is not None else gpt_settings.image_aspect_ratio,
            default_size=gpt_settings.image_size_nano_banana,
        )
        for warning in resolved.warnings:
            logger.warning(warning)
        if get_capability(provider=self.name, model=model) is None:
            return legacy_image_size, gpt_settings.image_aspect_ratio
        return resolved.tier, resolved.aspect

    async def _generate_image_via_content_creation_model(
        self,
        prompt: str,
        model: str,
        images: list[tuple[bytes, str]] | None = None,
        image_params: ImageGenParams | None = None,
    ) -> list[Image]:
        """Generate images with a Nano Banana content-creation model.

        Args:
            prompt: Text description of the image to generate.
            model: The Nano Banana content-creation model name.
            images: Optional reference images as (bytes, mime type) tuples,
                passed to the model as inline parts after the prompt.
            image_params: Optional per-call quality/resolution/aspect overrides.
                None keeps the current global-default behavior.

        Returns:
            List of images generated by the model.

        Raises:
            ServiceResponseError: When the model response contains no content parts.
        """
        image_size, aspect_ratio = self._resolve_image_call_params(model=model, image_params=image_params)

        generation_config = GenerateContentConfig(
            image_config=ImageConfig(
                aspect_ratio=aspect_ratio,
                image_size=image_size,
            )
        )
        image_parts = [Part.from_bytes(data=data, mime_type=mime_type) for data, mime_type in (images or [])]

        async with Client(api_key=gpt_settings.gemini_key, http_options=self.client_http_options).aio as client:
            response: GenerateContentResponse = await client.models.generate_content(
                model=model,
                contents=cast(ContentListUnion, [prompt, *image_parts]),
                config=generation_config,
            )
        if not response.parts:
            raise ServiceResponseError(provider=self.name, model=model, detail="No content-parts in response found")

        response_images: list[Image | None] = [part.as_image() for part in response.parts if part]
        return [image for image in response_images if image]

    async def _generate_image_by_imagen(
        self,
        prompt: str,
        model: str,
    ) -> list[Image]:
        if "preview" in model or "fast" in model:
            image_size = None
        else:
            image_size = gpt_settings.image_size_imagen

        generation_config = GenerateImagesConfig(
            aspect_ratio=gpt_settings.image_aspect_ratio,
            number_of_images=gpt_settings.image_n_choices,
            image_size=image_size,
        )
        async with Client(api_key=gpt_settings.gemini_key, http_options=self.client_http_options).aio as client:
            response: GenerateImagesResponse = await client.models.generate_images(
                model=model,
                prompt=prompt,
                config=generation_config,
            )
            images_in_response = response.images

            return [image for image in images_in_response if image]

    async def moderate_command(self, cmd: str, model: str | None = None) -> ModeratorsAnswer:
        moderator_model = model or self.default_moderation_model or self.default_model

        generation_config = GenerateContentConfig(
            system_instruction=MODERATOR_PROMPT,
            temperature=0.1,
            max_output_tokens=1024,
            presence_penalty=self.presence_penalty,
            frequency_penalty=self.frequency_penalty,
            response_schema=ModeratorsAnswer,
        )
        messages = [
            Message(role="user", content=cmd).to_google(),
        ]
        response: GenerateContentResponse = await self._generate_content(
            model=moderator_model,
            contents=cast(ContentListUnionDict, messages),
            config=generation_config,
        )
        answer = self._get_text(response)
        if not answer:
            return ModeratorsAnswer(verdict="declined", reason="no moderator answer received", status="error")

        answer = answer.strip("```").strip("json").strip()
        usage = get_usage_from_google_response(response_message=response)
        if application_settings.is_influx_configured:
            MetricsService.send_usage_metrics(metric=usage, model=moderator_model, provider=self.name)

        try:
            return ModeratorsAnswer.model_validate_json(answer)
        except Exception as e:
            logger.error(f"Error parsing moderator's response: {answer}. Error: {e}")
            return ModeratorsAnswer(verdict="declined", reason=answer, status="error")

    async def get_images(
        self,
        prompt: str,
        model: str | None = None,
        images: list[tuple[bytes, str]] | None = None,
        image_params: ImageGenParams | None = None,
    ) -> list[BytesIO]:
        """Generate images from a text prompt and optional reference images.

        Args:
            prompt: Text description of the image to generate.
            model: Image model name. Defaults to the provider's default image model.
            images: Optional reference images as (bytes, mime type) tuples. Supported
                by Nano Banana content-creation models only.
            image_params: Optional per-call quality/resolution/aspect overrides.
                None keeps the current global-default behavior.

        Returns:
            List of BytesIO objects with image data.

        Raises:
            ServiceResponseError: When reference images are provided for an
                ``imagen-*`` model, which does not accept image input.
        """
        selected_model = model or self.default_image_model

        if "imagen-" in selected_model:
            if images:
                raise ServiceResponseError(
                    provider=self.name,
                    model=selected_model,
                    detail="imagen models do not support image input; select a Nano Banana image model instead",
                )
            generated_images = await self._generate_image_by_imagen(prompt=prompt, model=selected_model)
        else:
            generated_images = await self._generate_image_via_content_creation_model(
                prompt=prompt, model=selected_model, images=images, image_params=image_params
            )

        return [BytesIO(image.image_bytes) for image in generated_images if image.image_bytes]

    @classmethod
    def is_image_ready_model(cls, model_name: str) -> bool:
        return "image" in model_name

    @classmethod
    def supports_image_input(cls, model: str) -> bool:
        """Check whether a specific model of this provider accepts image input for generation.

        Args:
            model: Model name to check.

        Returns:
            True for Nano Banana content-creation image models, False for
            ``imagen-*`` models and everything else.
        """
        name = model.removeprefix("models/")
        if name.startswith("imagen-"):
            return False
        return "image" in name

    def get_model_display_name(self, model_name: str) -> str:
        model_name_model_market_name_mapping = {
            "models/gemini-3-pro-image": "Nano Banana Pro",
            "models/gemini-3.1-flash-image": "Nano Banana 2",
            "models/gemini-2.5-flash-image": "Nano Banana",
        }
        if "gemini" in model_name.lower():
            for k, v in model_name_model_market_name_mapping.items():
                if k in model_name:
                    display_name = model_name.replace(k, v)
                    return super().get_model_display_name(model_name=display_name)

        if "imagen" in model_name:
            display_name = model_name.removeprefix("models/").rsplit("-generate-", 1)[0].replace("-", " ").title()
            return super().get_model_display_name(model_name=display_name)

        return super().get_model_display_name(model_name=model_name[7:])

    async def get_available_models(
        self, image_generation: bool = False, video_generation: bool = False
    ) -> list[ModelChangeSchema] | None:
        try:
            async with Client(api_key=gpt_settings.gemini_key, http_options=self.client_http_options).aio as aclient:
                models = await aclient.models.list()
        except Exception as e:
            logger.error(f"Failed to get available models for provider {self.name} due to exception: {e}")
            return None

        all_models = [
            ModelChangeSchema(
                provider=self.name,
                name=model.name,
                display_name=self.get_model_display_name(model.name),
                image_generation=self.is_image_ready_model(model.name),
                video_generation=False,
            )
            async for model in models
            if model.name
        ]
        return self.filter_and_return_list_of_models(
            models=all_models, image_generation=image_generation, video_generation=video_generation
        )

    async def speech(self, text: str, voice: str | None = None, model: str | None = None) -> bytes:
        voice = voice or self.tts_voice
        model = model or self.tts_model
        logger.info(f"Recording a voice message with model {model}...")

        generation_config = GenerateContentConfig(
            response_modalities=["AUDIO"],
            speech_config=SpeechConfig(
                voice_config=VoiceConfig(
                    prebuilt_voice_config=PrebuiltVoiceConfig(
                        voice_name=voice,
                    )
                )
            ),
        )

        response: GenerateContentResponse = await self._generate_content(
            model=model,
            contents=f"TTS the following: {text}",
            config=generation_config,
        )

        if not response.parts:
            raise ServiceResponseError(
                provider=self.name,
                model=model,
                detail=f"Gemini API returned a response w/o parts data: {response.model_dump()}",
            )

        response_part: Part = response.parts[0]
        if not response_part.inline_data:
            raise ServiceResponseError(
                provider=self.name,
                model=model,
                detail=f"No inline data found in the response.parts[0]: {response_part}",
            )

        data: bytes | None = response_part.inline_data.data

        if not data:
            raise ServiceResponseError(
                provider=self.name,
                model=model,
                detail=f"No data found inside the Blob object (inline data): {response_part.inline_data}",
            )

        buf = io.BytesIO()

        with wave.open(buf, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)  # PCM16 = 2 bytes
            w.setframerate(24000)
            w.writeframes(data)

        return buf.getvalue()

    async def transcribe(self, audio: BytesIO, model: str | None = None) -> str:
        model = model or self.default_stt_model
        logger.info(f"Transcribing audio with model {model}...")

        generation_config = GenerateContentConfig()

        response = await self._generate_content(
            model=model,
            contents=cast(
                ContentListUnion,
                [
                    "STT this audio clip",
                    Part.from_bytes(
                        data=audio.read(),
                        mime_type="audio/ogg",  # Telegram format
                    ),
                ],
            ),
            config=generation_config,
        )

        if application_settings.log_prompt_data:
            logger.info(f"Transcribed text: {response.text}")

        if result := response.text:
            return result

        raise ServiceResponseError(
            provider=self.name,
            model=model,
            detail=f"Could not transcribe audio message: empty text data in response: {response}",
        )

    async def vision(
        self, image: bytes, mime_type: str, model: str | None = None, prompt: str | None = None
    ) -> VisionResultSchema:
        model = model or self.default_vision_model
        prompt = prompt or "Describe the image in detail"
        logger.info(f"[{self.name}] Analyzing image with model {model}...")

        generation_config = GenerateContentConfig(
            response_schema=VisionResultSchema,
        )

        response = await self._generate_content(
            model=model,
            contents=cast(
                ContentListUnion,
                [
                    Part.from_bytes(
                        data=image,
                        mime_type=mime_type,
                    ),
                    prompt,
                ],
            ),
            config=generation_config,
        )

        result = response.text
        if not result:
            raise ServiceResponseError(
                provider=self.name,
                model=model,
                detail=f"Could not analyze image: empty text data in response: {response}",
            )

        try:
            parsed_result = VisionResultSchema.model_validate_json(json_data=result, extra="ignore")
        except Exception as e:
            raise ServiceResponseError(
                provider=self.name,
                model=model,
                detail=f"Could not analyze image or parse a result due to exception: {e}",
            ) from e

        logger.info(f"[{self.name}] Analyzed image: {parsed_result.short_description}")

        return parsed_result

    async def ocr(self, pdf: bytes, model: str | None = None) -> VisionResultSchema:
        """Extract text from a PDF document using Google Gemini's document vision.

        Args:
            pdf: The PDF file content as bytes.
            model: The model to use for OCR. Defaults to default_vision_model.

        Returns:
            VisionResultSchema containing the extracted text and descriptions.
        """
        model = model or self.default_ocr_model
        logger.info(f"[{self.name}] Extracting text from PDF with model {model}...")

        generation_config = GenerateContentConfig(
            response_schema=VisionResultSchema,
        )
        response = await self._generate_content(
            model=model,
            contents=cast(
                ContentListUnion,
                [
                    Part.from_bytes(
                        data=pdf,
                        mime_type="application/pdf",
                    ),
                    "Extract all text from this PDF document.",
                ],
            ),
            config=generation_config,
        )

        result = response.text
        if not result:
            raise ServiceResponseError(
                provider=self.name,
                model=model,
                detail="Could not extract text from PDF: empty text data in response",
            )

        try:
            parsed_result = VisionResultSchema.model_validate_json(json_data=result, extra="ignore")
        except Exception as e:
            raise ServiceResponseError(
                provider=self.name,
                model=model,
                detail=f"Could not extract text from PDF or parse a result due to exception: {e}",
            ) from e

        logger.info(f"[{self.name}] PDF text extracted successfully: {parsed_result.short_description}")

        return parsed_result
