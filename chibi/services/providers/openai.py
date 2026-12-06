import base64
import json
from io import BytesIO
from typing import Any, Literal, Optional, cast

from loguru import logger
from openai import NOT_GIVEN, BadRequestError, NotFoundError, Omit, omit
from openai.types import ImagesResponse, ReasoningEffort
from openai.types.chat import ChatCompletionContentPartTextParam, ChatCompletionUserMessageParam
from openai.types.chat.chat_completion_content_part_param import File, FileFile
from openai.types.chat.parsed_chat_completion import ParsedChatCompletion
from openai.types.responses import (
    Response,
    ResponseFunctionCallArgumentsDeltaEvent,
    ResponseFunctionToolCall,
    ResponseOutputItemAddedEvent,
    ResponseTextDeltaEvent,
)

from chibi.config import application_settings, gpt_settings
from chibi.exceptions import NoModelSelectedError, ServiceResponseError
from chibi.interfaces.interface import UserInterface
from chibi.models import FunctionSchema, Message, ToolSchema, User
from chibi.schemas.app import ChatResponseSchema, UsageSchema, VisionResultSchema
from chibi.services import context_measurement
from chibi.services.context_note import attach_context_note
from chibi.services.image_capabilities import ImageGenParams
from chibi.services.metrics import MetricsService
from chibi.services.providers.provider import OpenAIFriendlyProvider
from chibi.services.providers.streaming import (
    AckSentinelStreamSession,
    SayAnswerDeltaStreamer,
    delta_latched,
    delta_streaming_allowed,
)
from chibi.services.providers.terminal_calls import (
    TERMINAL_TOOL_NAMES,
    evaluate_turn_end,
    fold_terminal_calls_into_thoughts,
    forced_choice_applicable,
    honored_terminal_name,
    log_forced_choice_outcome,
    log_turn_misuse,
    offered_tool_definitions,
    partition_terminal_calls,
    plan_terminal_turn,
    resolve_turn_end_misuse,
)
from chibi.services.providers.tools import RegisteredChibiTools
from chibi.services.providers.tools.schemas import ToolCallSchema
from chibi.services.providers.utils import (
    collect_volatile_context_note,
    get_usage_msg,
    prepare_system_prompt,
    send_llm_thoughts,
)
from chibi.services.usage_cache import UsageCacheStore
from chibi.services.user import enforce_in_loop_budget

RESPONSES_ONLY_MODELS = {"gpt-5.2", "gpt-5.3", "gpt-5.4", "codex"}


class OpenAI(OpenAIFriendlyProvider):
    api_key = gpt_settings.openai_key
    chat_ready = True
    tts_ready = True
    stt_ready = True
    image_generation_ready = True
    moderation_ready = True
    vision_ready = True
    ocr_ready = True
    image_to_image_ready = True

    name = "OpenAI"
    model_name_prefixes = ["gpt", "o1", "o3", "o4"]
    model_name_keywords_exclude = ["audio", "realtime", "transcribe", "tts", "image"]
    base_url = "https://api.openai.com/v1"
    max_tokens = NOT_GIVEN
    default_model = "gpt-5.6-terra"
    default_image_model = "gpt-image-2"
    default_moderation_model = "gpt-5.4-mini"
    default_stt_model = "gpt-4o-transcribe"
    default_tts_model = "tts-1-hd"
    default_tts_voice = "nova"
    default_vision_model = "gpt-5.6-luna"
    default_ocr_model = "gpt-5.6-luna"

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
        """Get a chat response with Responses API fallback to Chat Completions.

        Args:
            messages: List of conversation messages.
            user: The user requesting the response.
            model: The model to use. Defaults to self.default_model.
            system_prompt: System prompt for the assistant.
            interface: Optional user interface for sending thoughts.
            track_prompt_size: When True, record the provider-reported prompt
                token count in the in-memory UsageCacheStore. Only genuine
                user-facing chat turns opt in; sub-agent and other internal
                calls keep the default False so they never overwrite the
                parent conversation's cached value.
            caller_storage_id: Session storage ID propagated from a parent
                request without an interface, or None.
            caller_thread_id: Session thread ID propagated from a parent
                request without an interface, or None.
            max_tokens: Optional per-call output-token cap; overrides the
                instance-level value when provided, exact old behavior when None.
            tool_interface: Optional detached interface injected only into the
                tool layer of the request; loop seams keep ``interface=None``.

        Returns:
            A tuple of the chat response schema and updated messages list.

        Raises:
            BadRequestError: If model is responses-only and request is invalid.
            NotFoundError: If model is responses-only and not found.
        """
        model = model or self.default_model

        # ``messages`` is the conversation list, mutated in place by the
        # Responses path below (the Chat Completions fallback mirrors its
        # traffic into a call-owned copy and returns the turn's messages
        # instead). The list's delta
        # over the call is the persisted form of the turn — this comparison
        # used to compare the list with itself and persisted nothing.
        history_size = len(messages)

        try:
            response, _ = await self._get_response_completion_response(
                messages=messages,
                model=model,
                user=user,
                system_prompt=system_prompt,
                interface=interface,
                track_prompt_size=track_prompt_size,
                caller_storage_id=caller_storage_id,
                caller_thread_id=caller_thread_id,
                max_tokens=max_tokens,
                tool_interface=tool_interface,
            )
        except (BadRequestError, NotFoundError) as e:
            # Dead in practice: OpenAIFriendlyProvider.__getattribute__
            # (chibi/services/providers/provider.py:747) converts raw SDK
            # errors into Service* exceptions before they can reach this
            # handler. Kept deliberately: removing it would change the
            # error surface outside this change's scope.
            # Only fallback for 400/404 errors (unsupported model or parameter)
            for substr in RESPONSES_ONLY_MODELS:
                if substr in model:
                    logger.warning(f"Responses-only model {model} failed: {e}. Not falling back.")
                    raise

            if delta_latched(interface):
                logger.warning(
                    f"Responses API failed for {model} after live deltas were emitted: {e}. Not falling back."
                )
                raise

            logger.warning(f"Responses API failed for {model}: {e}. Falling back to Chat Completions.")
            # The base implementation mirrors its traffic into a call-owned
            # copy and returns the fallback turn's messages instead of
            # mutating the caller's list; the Responses-path appends (if any)
            # stay in the caller's list slice.
            response, fallback_messages = await super().get_chat_response(
                messages=messages,
                user=user,
                model=model,
                system_prompt=system_prompt,
                interface=interface,
                track_prompt_size=track_prompt_size,
                caller_storage_id=caller_storage_id,
                caller_thread_id=caller_thread_id,
                max_tokens=max_tokens,
                tool_interface=tool_interface,
            )
            new_messages = messages[history_size:] + fallback_messages
            return response, new_messages

        new_messages = messages[history_size:]
        return response, new_messages

    @classmethod
    def is_image_ready_model(cls, model_name: str) -> bool:
        return "image" in model_name.lower()

    @classmethod
    def supports_image_input(cls, model: str) -> bool:
        """Check whether a specific model of this provider accepts image input for generation.

        Args:
            model: Model name to check.

        Returns:
            True for ``gpt-image-*`` models, False for ``dall-e-*`` models and
            everything else.
        """
        return model.removeprefix("models/").startswith("gpt-image")

    async def get_images(
        self,
        prompt: str,
        model: str | None = None,
        images: list[tuple[bytes, str]] | None = None,
        image_params: ImageGenParams | None = None,
    ) -> list[str] | list[BytesIO]:
        """Generate images from a text prompt and optional reference images.

        Args:
            prompt: Text description of the image to generate.
            model: Image model name. Defaults to the provider's default image model.
            images: Optional reference images as (bytes, mime type) tuples. Supported
                by ``gpt-image-*`` models only.
            image_params: Optional per-call quality/resolution/aspect overrides.
                None keeps the current global-default behavior.

        Returns:
            List of image URLs or BytesIO objects with image data.

        Raises:
            NoModelSelectedError: If no image model is selected.
            ServiceResponseError: If reference images are provided for a model that
                does not accept image input, or the API returns no image data.
        """
        selected_model = model or self.default_image_model
        if not selected_model:
            raise NoModelSelectedError(provider=self.name, detail="No image generation model selected")
        if images:
            if not self.supports_image_input(selected_model):
                raise ServiceResponseError(
                    provider=self.name,
                    model=selected_model,
                    detail="does not support image input; select a gpt-image model instead",
                )
            return await self._get_image_edit_response(
                prompt=prompt, model=selected_model, images=images, image_params=image_params
            )
        return await super().get_images(prompt=prompt, model=selected_model, images=None, image_params=image_params)

    async def _get_image_edit_response(
        self,
        prompt: str,
        model: str,
        images: list[tuple[bytes, str]],
        image_params: ImageGenParams | None = None,
    ) -> list[BytesIO]:
        """Edit images with a gpt-image model.

        Args:
            prompt: Text description of the edit to apply.
            model: The gpt-image model name.
            images: Reference images as (bytes, mime type) tuples.
            image_params: Optional per-call quality/resolution/aspect overrides.
                None keeps the current global-default behavior (the global size,
                no quality parameter).

        Returns:
            List of BytesIO objects with image data.

        Raises:
            ServiceResponseError: When the API response contains no image data.
        """
        multipart: list[tuple[str, bytes, str]] = []
        for index, (data, mime_type) in enumerate(images):
            extension = mime_type.split("/")[-1].replace("jpeg", "jpg")
            multipart.append((f"image_{index}.{extension}", data, mime_type))
        if image_params is None:
            # Legacy behavior: the global size only, no quality parameter.
            edit_quality: str | Omit | None = None
            size: str | None = self.image_size
        else:
            edit_quality, size = self._resolve_image_call_params(model=model, image_params=image_params)
        response = await self.client.images.edit(
            model=model,
            prompt=prompt,
            image=multipart,
            n=gpt_settings.image_n_choices,
            quality=cast(
                "Optional[Literal['low', 'medium', 'high', 'xhigh', 'max', 'auto', 'standard']] | Omit",
                edit_quality if edit_quality is not None else omit,
            ),
            size=size,
            timeout=gpt_settings.timeout,
        )
        if not response.data:
            raise ServiceResponseError(provider=self.name, model=model, detail="No image data received.")
        return [BytesIO(base64.b64decode(image.b64_json)) for image in response.data if image.b64_json]

    async def _get_image_generation_response(
        self, prompt: str, model: str, image_params: ImageGenParams | None = None
    ) -> ImagesResponse:
        """Generate images with a gpt-image model, honoring per-call overrides.

        Args:
            prompt: Text description of the image to generate.
            model: The gpt-image model name.
            image_params: Optional per-call quality/resolution/aspect overrides.
                None keeps the current global-default behavior.

        Returns:
            The ImagesResponse from the API.
        """
        quality, size = self._resolve_image_call_params(model=model, image_params=image_params)
        return await self.client.images.generate(
            model=model,
            prompt=prompt,
            n=gpt_settings.image_n_choices,
            quality=cast(
                "Optional[Literal['low', 'medium', 'high', 'xhigh', 'max', 'auto', 'standard', 'hd']] | Omit",
                quality,
            ),
            size=size,
            timeout=gpt_settings.timeout,
        )

    def get_model_display_name(self, model_name: str) -> str:
        if "dall" in model_name:
            return model_name.replace("dall-e-", "DALL·E ")

        model_display_name = super().get_model_display_name(model_name=model_name)

        if "Gpt" in model_display_name:
            model_display_name = model_display_name.replace("Gpt ", "GPT-")
        return model_display_name

    def get_reasoning_effort_value(self, model_name: str) -> ReasoningEffort | Omit | None:
        if "chat" in model_name:
            return omit
        if "gpt-5" in model_name:
            return "medium"
        return omit

    def _get_temperature_value(self, model_name: str) -> float | Omit:
        if model_name.startswith("o"):
            return omit
        if model_name.startswith("gpt-5"):
            return omit
        return getattr(self, "temperature", gpt_settings.temperature)

    async def _stream_response_completion(
        self,
        request_kwargs: dict[str, Any],
        interface: UserInterface | None,
    ) -> Response:
        """Stream a Responses API completion and return the final response.

        Emits one live delta per output-text delta event via the interface
        until the earliest function-call-arguments delta in the stream;
        reasoning summary deltas are never streamed. The streamed arguments of
        the first ``say`` function call are decoded as well, so the answer of a
        turn that ends through ``say`` reaches the client live instead of only
        in the result frame. The final aggregated
        Response is obtained from the stream itself, so the downstream
        non-streaming processing stays unchanged. The stream is always
        closed explicitly, also on cancellation. A mid-stream 400/404
        before any delta was emitted retries non-streaming outside the
        session, so the aborted attempt's speculative held-back text is
        discarded instead of flushed ahead of the regenerated answer.

        Args:
            request_kwargs: Non-streaming request parameters shared with the
                fallback path.
            interface: The active user interface, if any.

        Returns:
            The final aggregated Response object.

        Raises:
            BadRequestError: When the API rejects the streaming request after
                live deltas were already emitted (the retry latch forbids a
                transparent re-request at that point).
            NotFoundError: When the API reports an unknown model after live
                deltas were already emitted.
        """
        stream_kwargs = {key: value for key, value in request_kwargs.items() if key != "stream"}
        tool_call_signal = False
        say_answer = SayAnswerDeltaStreamer()
        call_names: dict[int, str] = {}
        call_arguments: dict[int, str] = {}
        try:
            async with AckSentinelStreamSession(interface) as deltas:
                async with self.get_client().responses.stream(**stream_kwargs) as stream:
                    async for event in stream:
                        if isinstance(event, ResponseOutputItemAddedEvent):
                            item = event.item
                            if isinstance(item, ResponseFunctionToolCall):
                                call_names[event.output_index] = item.name
                                call_arguments.setdefault(event.output_index, "")
                        elif isinstance(event, ResponseTextDeltaEvent):
                            if not tool_call_signal and event.delta:
                                await deltas.emit(event.delta)
                        elif isinstance(event, ResponseFunctionCallArgumentsDeltaEvent):
                            tool_call_signal = True
                            accumulated = call_arguments.get(event.output_index, "") + event.delta
                            call_arguments[event.output_index] = accumulated
                            say_answer_delta = say_answer.update(
                                tool_name=call_names.get(event.output_index),
                                raw_arguments=accumulated,
                                index=event.output_index,
                            )
                            if say_answer_delta:
                                await deltas.emit(say_answer_delta)
                    return await stream.get_final_response()
        except (BadRequestError, NotFoundError) as stream_error:
            # Some gateways reject the streaming Responses request with a
            # 400/404. The fallback to a non-streaming request is handled
            # here — inside the helper — because the class-level
            # ``__getattribute__`` error-conversion wrapper turns raw SDK
            # errors into ServiceResponseError before they can reach any
            # outer handler. The handler sits outside the session on
            # purpose: the propagating error exits it as an abort, so a
            # never-released gate's speculative held-back text is
            # discarded rather than flushed ahead of the regenerated
            # answer.
            if delta_latched(interface):
                raise
            logger.warning(
                f"{self.name}/{request_kwargs.get('model', 'unknown')} rejected the streaming request "
                f"({stream_error}). Falling back to a non-streaming request."
            )
            return await self.get_client().responses.create(**request_kwargs)

    async def _get_response_completion_response(
        self,
        messages: list[Message],
        model: str,
        user: User,
        caller_storage_id: int,
        caller_thread_id: int,
        system_prompt: str | None = None,
        interface: UserInterface | None = None,
        track_prompt_size: bool = False,
        max_tokens: int | None = None,
        repair_used: bool = False,
        tool_interface: UserInterface | None = None,
    ) -> tuple[ChatResponseSchema, list[Message]]:
        """Get a chat response using the OpenAI Responses API.

        Args:
            messages: List of conversation messages.
            model: The model to use for the response.
            user: The user requesting the response.
            system_prompt: Optional system prompt to use as instructions.
            interface: Optional user interface for sending thoughts.
            track_prompt_size: When True, record the reported prompt token
                count in UsageCacheStore. Defaults to False so internal
                callers (sub-agent, fallback retries) never corrupt the
                parent conversation's cached value.
            caller_storage_id: Session storage ID propagated from a parent
                request without an interface, or None.
            caller_thread_id: Session thread ID propagated from a parent
                request without an interface, or None.
            max_tokens: Optional per-call output-token cap; overrides the
                instance-level value when provided, exact old behavior when None.
            tool_interface: Optional detached interface injected only into the
                tool layer of the request; loop seams keep ``interface=None``.

        Returns:
            A tuple of the chat response schema and updated messages list.

        Raises:
            ServiceResponseError: If the response contains no output.
        """
        input_items: list[dict] = []
        for msg in messages:
            input_items.extend(msg.to_responses_items())

        # The volatile context note travels on the last converted user item,
        # never on a Message object and never in the instructions. The
        # input_items are rebuilt from the (never-mutated) Message list on
        # every call of this method, including each in-loop recursion, so every
        # request gets a fresh note and no attempt can inherit a stale one; the
        # marker check in attach_context_note keeps the note single even if a
        # payload arrives already carrying it (e.g. the Chat Completions
        # fallback sharing history with this path).
        attach_context_note(
            input_items,
            collect_volatile_context_note(user_id=user.id, interface=interface, conversation_messages=messages),
        )

        instructions: str | Omit = omit
        if system_prompt:
            instructions = await prepare_system_prompt(
                base_system_prompt=system_prompt,
                user_id=user.id,
                interface=interface,
                conversation_messages=list(messages),
                thread_id=caller_thread_id,
            )

        reasoning_effort = self.get_reasoning_effort_value(model_name=model)
        tools = [
            self.adapt_tool_for_responses(t)
            for t in offered_tool_definitions(
                definitions=RegisteredChibiTools.get_tool_definitions(), interface=interface
            )
        ]

        request_kwargs: dict[str, Any] = {
            "model": model,
            "instructions": instructions,
            "input": input_items,
            "tools": tools,
            # Forced choice (optimisation only; the turn-end validator is the
            # guarantee): "required" rather than the named function form, for
            # the same reason as the chat-completions loop — the turn may end
            # via either terminal tool and may need work calls first. Gated on
            # the single switch AND interface presence (D1: the terminal tools
            # are offered exactly then).
            "tool_choice": "required" if forced_choice_applicable(interface=interface) else "auto",
            "max_output_tokens": max_tokens if max_tokens is not None else self._get_max_tokens_value(model_name=model),
            "temperature": self._get_temperature_value(model_name=model),
            "timeout": self.timeout,
            "stream": False,
        }

        if reasoning_effort not in (omit, None):
            request_kwargs["reasoning"] = {"effort": reasoning_effort}

        if delta_streaming_allowed(interface):
            # The streaming helper handles its own pre-first-delta fallback to a
            # non-streaming request: raw SDK errors (BadRequestError/NotFoundError)
            # are converted into ServiceResponseError by the ``__getattribute__``
            # wrapper on the way out of any method call, so they can only be
            # handled inside the helper itself.
            response = await self._stream_response_completion(request_kwargs=request_kwargs, interface=interface)
        else:
            response = await self.get_client().responses.create(**request_kwargs)

        if not response.output:
            raise ServiceResponseError(
                provider=self.name,
                model=model,
                detail="Unexpected (empty) response received",
            )

        answer: str = response.output_text or ""

        # Extract reasoning from response.output if present
        reasoning_items = [item for item in response.output if getattr(item, "type", None) == "reasoning"]
        if reasoning_items:
            reasoning_text = " ".join(
                getattr(item, "summary", "") or getattr(item, "text", "") or "" for item in reasoning_items
            ).strip()
            if reasoning_text:
                await send_llm_thoughts(thoughts=reasoning_text, interface=interface)

        usage = UsageSchema()
        if response.usage:
            usage = UsageSchema(
                prompt_tokens=response.usage.input_tokens,
                completion_tokens=response.usage.output_tokens,
                total_tokens=response.usage.total_tokens,
            )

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
                message_count=len(messages),
            )
        if application_settings.is_influx_configured:
            MetricsService.send_usage_metrics(metric=usage, model=model, provider=self.name, user=user)
        usage_message = get_usage_msg(usage=usage)

        tool_call_items = [item for item in response.output if isinstance(item, ResponseFunctionToolCall)]

        if not tool_call_items:
            if forced_choice_applicable(interface=interface):
                # A forced request answered with prose: the force was ignored.
                log_forced_choice_outcome(model=model, provider_name=self.name, interface=interface, outcome="ignored")
            messages.append(Message(role="assistant", content=answer))
            verdict = evaluate_turn_end(
                interface=interface,
                answer=answer,
                ended_by_terminal_call=False,
                terminal_tool_name=None,
                conversation=messages,
            )
            if verdict.outcome == "misuse":
                return await resolve_turn_end_misuse(
                    verdict=verdict,
                    model=model,
                    provider_name=self.name,
                    interface=interface,
                    repair_used=repair_used,
                    append_nudge=lambda nudge_text: messages.append(Message(role="user", content=nudge_text)),
                    reissue=lambda retried: self._get_response_completion_response(
                        messages=messages,
                        model=model,
                        user=user,
                        system_prompt=system_prompt,
                        interface=interface,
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

        logger.log("CALL", f"{model} requested the call of {len(tool_call_items)} tools.")

        thoughts = answer or "No thoughts"
        if answer:
            await send_llm_thoughts(thoughts=thoughts, interface=interface)
        logger.log("THINK", f"{model}: {thoughts}. {usage_message}")

        calls = [
            ToolCallSchema(
                tool_name=item.name,
                args=json.loads(item.arguments) if item.arguments else {},
            )
            for item in tool_call_items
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
                tool_call_items = [item for item in tool_call_items if item.name not in TERMINAL_TOOL_NAMES]
                calls = work_calls
            else:
                plan = plan_terminal_turn(terminal_calls=terminal_calls, thoughts=answer)
                logger.log("CALL", f"{model} called the terminal tool {terminal_calls[0].tool_name}; ending the turn.")
                if forced_choice_applicable(interface=interface):
                    log_forced_choice_outcome(
                        model=model, provider_name=self.name, interface=interface, outcome="honoured"
                    )
                verdict = evaluate_turn_end(
                    interface=interface,
                    answer=plan.answer,
                    ended_by_terminal_call=True,
                    terminal_tool_name=honored_terminal_name(terminal_calls),
                    conversation=messages,
                )
                if verdict.outcome != "misuse" and repair_used:
                    log_turn_misuse(
                        model=model, provider_name=self.name, interface=interface, kind=None, action="recovered"
                    )
                if plan.message is not None:
                    messages.append(plan.message)
                if verdict.outcome == "misuse":
                    return await resolve_turn_end_misuse(
                        verdict=verdict,
                        model=model,
                        provider_name=self.name,
                        interface=interface,
                        repair_used=repair_used,
                        append_nudge=lambda nudge_text: messages.append(Message(role="user", content=nudge_text)),
                        reissue=lambda retried: self._get_response_completion_response(
                            messages=messages,
                            model=model,
                            user=user,
                            system_prompt=system_prompt,
                            interface=interface,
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

        assistant_message = Message(
            role="assistant",
            content=answer,
            tool_calls=[
                ToolSchema(
                    id=item.call_id,
                    type="function",
                    function=FunctionSchema(
                        name=item.name,
                        arguments=item.arguments,
                    ),
                )
                for item in tool_call_items
            ],
        )
        messages.append(assistant_message)

        for item, result in zip(tool_call_items, results):
            tool_result_message = Message(
                role="tool",
                content=result.model_dump_json(),
                tool_call_id=item.call_id,
            )
            messages.append(tool_result_message)

        logger.log("CALL", "All the function results have been obtained. Returning them to the LLM...")
        # In-loop budget check: on this path the request list IS the Message
        # mirror, so the mask is computed over the list actually sent and the
        # filtered list itself is passed into the recursion, the alignment
        # holds for every drop of the turn by construction.
        keep_mask = await enforce_in_loop_budget(
            provider=self,
            model=model,
            storage_id=caller_storage_id,
            thread_id=caller_thread_id,
            conversation_messages=list(messages),
        )
        if not all(keep_mask):
            messages = [msg for msg, keep in zip(messages, keep_mask) if keep]
        return await self._get_response_completion_response(
            messages=messages,
            model=model,
            user=user,
            system_prompt=system_prompt,
            interface=interface,
            track_prompt_size=track_prompt_size,
            caller_storage_id=caller_storage_id,
            caller_thread_id=caller_thread_id,
            max_tokens=max_tokens,
            repair_used=repair_used,
            tool_interface=tool_interface,
        )

    async def ocr(self, pdf: bytes, model: str | None = None) -> VisionResultSchema:
        """Extract text from a PDF document using OpenAI's vision/OCR capabilities.

        Args:
            pdf: The PDF file content as bytes.
            model: The model to use for OCR. Defaults to default_vision_model.

        Returns:
            VisionResultSchema containing the extracted text and descriptions.
        """
        model = model or self.default_ocr_model
        logger.info(f"[{self.name}] Extracting text from PDF with model {model}...")

        # Encode PDF to base64
        pdf_base64 = base64.b64encode(pdf).decode("utf-8")
        file_data = f"data:application/pdf;base64,{pdf_base64}"

        # Build the message content with the PDF file
        content: list[ChatCompletionContentPartTextParam | File] = [
            File(
                type="file",
                file=FileFile(
                    filename="document.pdf",
                    file_data=file_data,
                ),
            ),
            ChatCompletionContentPartTextParam(
                type="text",
                text="Extract all text from this PDF. Provide a short description and full text content.",
            ),
        ]

        # Use parse() for structured output with Pydantic models
        response: ParsedChatCompletion[VisionResultSchema] = await self.get_client().chat.completions.parse(
            model=model,
            messages=[
                ChatCompletionUserMessageParam(
                    role="user",
                    content=content,
                )
            ],
            response_format=VisionResultSchema,
            # max_tokens=4096,
        )

        if not response.choices:
            raise ServiceResponseError(
                provider=self.name,
                model=model,
                detail="Could not extract text from PDF: empty response",
            )

        result = response.choices[0].message
        if not result or not result.parsed:
            raise ServiceResponseError(
                provider=self.name,
                model=model,
                detail="Could not extract text from PDF: empty parsed result",
            )

        logger.info(f"[{self.name}] PDF text extracted successfully: {result.parsed.short_description}...")
        return result.parsed

    async def vision(
        self,
        image: bytes,
        mime_type: str,
        model: str | None = None,
        prompt: str | None = None,
    ) -> VisionResultSchema:
        """Analyze an image using OpenAI's Responses API with structured output.

        Args:
            image: The image file content as bytes.
            mime_type: The MIME type of the image (e.g., "image/jpeg").
            model: The model to use for vision analysis. Defaults to default_vision_model.
            prompt: Custom prompt for the vision analysis. Defaults to a generic description prompt.

        Returns:
            VisionResultSchema containing the image description and extracted text.

        Raises:
            NoModelSelectedError: If no vision model is configured.
            ServiceResponseError: If the response is empty or cannot be parsed.
        """
        model = model or self.default_vision_model
        if not model:
            raise NoModelSelectedError(provider=self.name, detail="No vision model selected")
        prompt = prompt or "Describe the image in detail."
        logger.info(f"[{self.name}] Analyzing image with model {model}...")

        image_base64 = base64.b64encode(image).decode("utf-8")
        data_url = f"data:{mime_type};base64,{image_base64}"

        request_kwargs: dict[str, Any] = {
            "model": model,
            "input": [
                {
                    "role": "user",
                    "content": [
                        {"type": "input_text", "text": prompt},
                        {"type": "input_image", "image_url": data_url},
                    ],
                }
            ],
            "text": {
                "format": {
                    "type": "json_schema",
                    "name": "vision_result",
                    "schema": VisionResultSchema.model_json_schema(),
                }
            },
            "max_output_tokens": 4096,
        }

        response = await self.get_client().responses.create(**request_kwargs)

        if not response.output_text:
            raise ServiceResponseError(
                provider=self.name,
                model=model,
                detail="Could not analyze image: empty response",
            )

        try:
            result = VisionResultSchema.model_validate_json(response.output_text)
        except Exception as e:
            raise ServiceResponseError(
                provider=self.name,
                model=model,
                detail=f"Could not parse vision response: {e}",
            )

        logger.info(f"[{self.name}] Image analyzed successfully: {result.short_description}...")
        return result
